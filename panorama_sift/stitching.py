# -*- coding: utf-8 -*-
"""Composition des homographies, projection, fusion et recadrage."""

from typing import List, Tuple

import cv2
import numpy as np

from .models import PanoramaError, PanoramaParams, PipelineResult


def blend_images(images: List[np.ndarray], masks: List[np.ndarray],
                 homographies: List[np.ndarray], translation: np.ndarray,
                 canvas_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Projette images et masks avec homographies et translation. Renvoie les couleurs fusionnées et la couverture sur canvas_size."""
    canvas_width, canvas_height = canvas_size
    weighted_sum = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)
    weight_total = np.zeros((canvas_height, canvas_width), dtype=np.float32)

    for image, source_mask, homography in zip(images, masks, homographies):
        full_transform = translation @ homography

        warped = cv2.warpPerspective(image, full_transform, canvas_size, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        coverage = cv2.warpPerspective(source_mask, full_transform,
                                       canvas_size, flags=cv2.INTER_NEAREST)
        # Évite le liseré d’interpolation.
        coverage = cv2.erode(coverage, np.ones((3, 3), np.uint8))

        # Pondère selon la distance au bord.
        weights = cv2.distanceTransform(coverage, cv2.DIST_L2, 3)
        weighted_sum += warped.astype(np.float32) * weights[:, :, None]
        weight_total += weights

    valid_mask = weight_total > 0
    panorama = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    safe_total = np.where(valid_mask, weight_total, 1.0)[:, :, None]
    panorama[valid_mask] = np.clip(weighted_sum / safe_total, 0, 255).astype(np.uint8)[valid_mask]
    return panorama, valid_mask


def assemble_panorama(images: List[np.ndarray], masks: List[np.ndarray],
                      pair_homographies: List[np.ndarray],
                      params: PanoramaParams, result: PipelineResult) -> np.ndarray:
    """Assemble images et masks grâce aux homographies des paires successives.

    params choisit le repère et le recadrage. Remplit result avec les diagnostics
    géométriques et renvoie le panorama BGR recadré.
    """
    image_count = len(images)
    reference_index = image_count // 2 if params.reference == "centre" else 0
    result.reference_index = reference_index

    homographies = compute_homographies_to_reference(pair_homographies, reference_index)
    result.homographies_to_reference = homographies

    translation, canvas_size = compute_canvas(images, homographies, params.max_canvas_pixels)
    result.canvas_size = canvas_size

    panorama, valid_mask = blend_images(images, masks, homographies, translation, canvas_size)
    cropped, crop_box = crop_panorama(panorama, valid_mask, params.crop_mode)
    result.crop_box = crop_box
    if cropped.size == 0:
        raise PanoramaError("Le panorama final est vide après recadrage.")
    return cropped


def compute_homographies_to_reference(pair_homographies: List[np.ndarray],
                                      reference_index: int) -> List[np.ndarray]:
    """Compose les matrices gauche → droite vers reference_index. Renvoie une matrice par image."""
    image_count = len(pair_homographies) + 1
    if not 0 <= reference_index < image_count:
        raise PanoramaError("Indice d’image de référence invalide.")
    homographies = [np.eye(3) for _ in range(image_count)]
    for i in range(reference_index - 1, -1, -1):          # images à gauche
        homographies[i] = homographies[i + 1] @ pair_homographies[i]
    for i in range(reference_index + 1, image_count):     # images à droite
        try:
            homographies[i] = homographies[i - 1] @ np.linalg.inv(pair_homographies[i - 1])
        except np.linalg.LinAlgError as error:
            raise PanoramaError("Une homographie est singulière.") from error
    if any(not np.isfinite(h).all() or abs(h[2, 2]) < 1e-12 for h in homographies):
        raise PanoramaError("Transformation composée non exploitable.")
    return [h / h[2, 2] for h in homographies]


def compute_canvas(images: List[np.ndarray], homographies: List[np.ndarray],
                   max_canvas_pixels: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Projette les images avec leurs homographies. Respecte max_canvas_pixels et renvoie la translation et la taille."""
    if not images or len(images) != len(homographies):
        raise PanoramaError("Chaque image doit avoir une transformation.")
    all_corners = []
    for image, homography in zip(images, homographies):
        height, width = image.shape[:2]
        corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], dtype=np.float64)
        projected = corners @ homography.T
        if not np.isfinite(projected).all() or np.any(projected[:, 2] <= 1e-9):
            raise PanoramaError(
                "Les transformations calculées sont incohérentes (une image passerait « derrière » la caméra). "
                "Vérifiez l'ordre des images et réduisez les changements de perspective."
            )
        all_corners.append(projected[:, :2] / projected[:, 2:3])
    all_corners = np.vstack(all_corners)

    x_min, y_min = np.floor(all_corners.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0)).astype(int)
    canvas_width, canvas_height = int(x_max - x_min), int(y_max - y_min)

    if canvas_width <= 0 or canvas_height <= 0:
        raise PanoramaError("Le panorama calculé est vide.")
    if canvas_width * canvas_height > max_canvas_pixels:
        raise PanoramaError(
            f"Le panorama serait démesuré ({canvas_width} x {canvas_height} px). Les homographies se sont "
            "probablement accumulées avec des erreurs : vérifiez l'ordre des images et le chevauchement."
        )

    # Ramène l’origine du canevas à (0, 0).
    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    return translation, (canvas_width, canvas_height)


def largest_inner_rectangle(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Renvoie les bornes (x0, y0, x1, y1) du plus grand rectangle valide dans mask."""
    height, width = mask.shape
    column_heights = [0] * width
    best_area, best_box = 0, (0, 0, 0, 0)
    for y in range(height):
        row = mask[y]
        column_heights = [h + 1 if row[x] else 0 for x, h in enumerate(column_heights)]
        stack: List[Tuple[int, int]] = []  # couples (x de départ, hauteur)
        for x in range(width + 1):
            current = column_heights[x] if x < width else 0
            start = x
            while stack and stack[-1][1] >= current:
                start, stack_height = stack.pop()
                area = stack_height * (x - start)
                if area > best_area:
                    best_area = area
                    best_box = (start, y - stack_height + 1, x, y + 1)
            stack.append((start, current))
    return best_box


def crop_panorama(panorama: np.ndarray, valid_mask: np.ndarray,
                  crop_mode: str) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Applique crop_mode à panorama selon valid_mask. Renvoie l’image et les bornes du cadre."""
    height, width = valid_mask.shape
    if not valid_mask.any():
        raise PanoramaError("Le panorama obtenu est vide (aucun pixel valide).")
    if crop_mode == "aucun":
        return panorama, (0, 0, width, height)

    rows = np.where(valid_mask.any(axis=1))[0]
    cols = np.where(valid_mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        raise PanoramaError("Le panorama obtenu est vide (aucun pixel valide).")
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1

    if crop_mode == "interieur":
        # Recherche rapide sur un masque réduit.
        sub_mask = valid_mask[y0:y1, x0:x1]
        scale = max(1, int(np.ceil(max(sub_mask.shape) / 400)))
        small = cv2.resize(sub_mask.astype(np.uint8), (max(1, round(sub_mask.shape[1] / scale)),
                            max(1, round(sub_mask.shape[0] / scale))),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        small = cv2.erode(small.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        sx0, sy0, sx1, sy1 = largest_inner_rectangle(small)
        if (sx1 - sx0) * (sy1 - sy0) > 0:
            margin = scale + 1  # petite marge de sécurité après remise à l'échelle
            nx0, ny0 = x0 + sx0 * scale + margin, y0 + sy0 * scale + margin
            nx1, ny1 = x0 + sx1 * scale - margin, y0 + sy1 * scale - margin
            if nx1 > nx0 and ny1 > ny0 and valid_mask[ny0:ny1, nx0:nx1].all():
                return panorama[ny0:ny1, nx0:nx1], (nx0, ny0, nx1, ny1)

        # Recalcule si le cadre réduit échoue.
        sx0, sy0, sx1, sy1 = largest_inner_rectangle(sub_mask)
        x0, y0, x1, y1 = x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1

    return panorama[y0:y1, x0:x1], (x0, y0, x1, y1)

