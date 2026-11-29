# -*- coding: utf-8 -*-
"""Chargement, préparation, détection SIFT et encodage des images."""

import io
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .models import DiagonalCrops, FeatureSet, ImageFile, PanoramaError, PreparedImage


def _load_image_and_mask(file_bytes: bytes, name: str,
                         detect_padding: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Décode une image BGR et son masque de pixels valides.

    file_bytes contient le fichier et name sert aux diagnostics. detect_padding
    active la détection de fonds opaques. Renvoie le couple (BGR, masque).
    """
    if not file_bytes:
        raise PanoramaError(f"« {name} » : le fichier est vide.")
    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image)
            has_alpha = "A" in pil_image.getbands() or "transparency" in pil_image.info
            if has_alpha:
                rgba = np.array(pil_image.convert("RGBA"))
                rgb = rgba[:, :, :3]
                valid_mask = np.where(rgba[:, :, 3] > 8, 255, 0).astype(np.uint8)
            else:
                rgb = np.array(pil_image.convert("RGB"))
                valid_mask = (_triangular_padding_mask(rgb) if detect_padding
                              else np.full(rgb.shape[:2], 255, np.uint8))
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise PanoramaError(
            f"« {name} » n'est pas une image valide (fichier corrompu ou format "
            "non pris en charge). Formats acceptés : PNG, JPG, JPEG, BMP, WEBP, TIF."
        )
    if rgb.ndim != 3 or rgb.shape[0] < 100 or rgb.shape[1] < 100:
        raise PanoramaError(
            f"« {name} » est trop petite (minimum 100 x 100 pixels) pour être traitée."
        )
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr[valid_mask == 0] = 0
    return bgr, valid_mask


def load_image_from_bytes(file_bytes: bytes, name: str) -> np.ndarray:
    """Décode file_bytes, identifiés par name, et renvoie le tableau BGR."""
    image_bgr, _ = _load_image_and_mask(file_bytes, name)
    return image_bgr


def resize_keep_ratio(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Renvoie image_bgr réduite à max_side pixels sur le grand côté si nécessaire."""
    if max_side < 1:
        raise PanoramaError("La taille maximale doit être positive.")
    height, width = image_bgr.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return image_bgr
    scale = max_side / longest_side
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)


def prepare_images(files: List[ImageFile], max_side: int,
                   diagonal_crops: DiagonalCrops | None = None) -> List[PreparedImage]:
    """Prépare les couples nom/octets dans leur ordre d’entrée.

    max_side limite le plus grand côté. diagonal_crops associe un indice
    d’image à sa découpe manuelle. Renvoie les images BGR et leurs masques.
    """
    if len(files) < 2:
        raise PanoramaError(
            "Il faut au minimum deux images pour créer un panorama "
            f"({len(files)} image(s) fournie(s))."
        )
    prepared: List[PreparedImage] = []
    for index, (name, content) in enumerate(files):
        crop = diagonal_crops.get(index) if diagonal_crops else None
        image_bgr, valid_mask = _load_image_and_mask(content, name, detect_padding=crop is None)
        height, width = image_bgr.shape[:2]
        if crop is not None:
            valid_mask[~diagonal_mask((height, width), crop)] = 0
            image_bgr[valid_mask == 0] = 0
        resized_bgr = resize_keep_ratio(image_bgr, max_side)
        if resized_bgr.shape[:2] != valid_mask.shape:
            valid_mask = cv2.resize(
                valid_mask,
                (resized_bgr.shape[1], resized_bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        if not valid_mask.any():
            raise PanoramaError(f"« {name} » ne contient aucun pixel valide après découpe.")
        prepared.append(
            PreparedImage(
                name=name,
                bgr=resized_bgr,
                valid_mask=valid_mask,
                original_size=(width, height),
            )
        )
    return prepared


def encode_image(image_bgr: np.ndarray, extension: str = ".png") -> bytes:
    """Encode une image BGR en PNG ou JPEG (octets) pour le téléchargement."""
    parameters = [cv2.IMWRITE_JPEG_QUALITY, 95] if extension in (".jpg", ".jpeg") else []
    success, buffer = cv2.imencode(extension, image_bgr, parameters)
    if not success:
        raise PanoramaError("Échec de l'encodage de l'image pour le téléchargement.")
    return buffer.tobytes()

def _triangular_padding_mask(rgb: np.ndarray) -> np.ndarray:
    """Repère les aplats diagonaux dans rgb et renvoie un masque uint8 (0 ou 255)."""
    height, width = rgb.shape[:2]
    valid = np.full((height, width), 255, np.uint8)
    # Tolérance aux artefacts JPEG.
    for candidate in (np.all(rgb >= 245, axis=2), np.all(rgb <= 12, axis=2)):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            candidate.astype(np.uint8), connectivity=8
        )
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < 0.02 * height * width:
                continue
            component = labels == label
            # Teste les diagonales dans les deux axes.
            orientations = (component, component[:, ::-1],
                            component.T, component.T[:, ::-1])
            if any(_has_diagonal_edge(region) for region in orientations):
                valid[component] = 0
    return valid


def _has_diagonal_edge(region: np.ndarray) -> bool:
    """Renvoie True si la région booléenne part d’un coin et suit une diagonale."""
    height, width = region.shape
    if not (region[0, 0] or region[-1, 0]) or region[:, -1].sum() > 0.05 * height:
        return False
    counts = region.sum(axis=1)
    rows = np.flatnonzero(counts)
    if rows.size < max(12, 0.2 * height):
        return False
    # L’aplat doit partir du bord sans trou.
    ends = width - 1 - region[rows, ::-1].argmax(axis=1)
    good = region[rows, 0] & (counts[rows] == ends + 1)
    if good.sum() < 0.85 * rows.size:
        return False
    x, y = rows[good], ends[good]
    if np.ptp(y) < max(8, 0.08 * width):
        return False
    predicted = np.polyval(np.polyfit(x, y, 1), x)
    return np.mean(np.abs(y - predicted)) <= max(2.0, 0.02 * np.ptp(y))


def diagonal_mask(shape: tuple[int, int], crop: tuple[float, float, bool]) -> np.ndarray:
    """Calcule le masque d’une découpe sans modifier l’image.

    shape donne (hauteur, largeur). crop contient les hauteurs en pourcentage
    aux bords gauche et droit et True pour garder le dessus.
    Renvoie un tableau booléen de même taille que l’image.
    """
    height, width = shape
    left, right, keep_above = crop
    boundary = np.linspace(left, right, width) * (height - 1) / 100
    rows = np.arange(height)[:, None]
    return rows <= boundary if keep_above else rows >= boundary


def detect_sift_features(image_bgr: np.ndarray,
                         valid_mask: np.ndarray | None = None) -> FeatureSet:
    """Calcule les points et descripteurs SIFT de image_bgr, dans valid_mask si fourni."""
    sift = cv2.SIFT_create()  # disponible dans le paquet principal depuis OpenCV 4.4
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray, valid_mask)
    return FeatureSet(keypoints=keypoints, descriptors=descriptors)


def draw_keypoints_image(image_bgr: np.ndarray, features: FeatureSet,
                         max_drawn: int = 500) -> np.ndarray:
    """Dessine jusqu’à max_drawn points de features sur image_bgr et renvoie le visuel BGR."""
    strongest = sorted(features.keypoints, key=lambda kp: kp.response, reverse=True)
    return cv2.drawKeypoints(
        image_bgr,
        strongest[:max_drawn],
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

