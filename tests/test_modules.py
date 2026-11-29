"""Contrats unitaires du moteur et du point d’entrée Streamlit."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app import input_signature
from panorama_sift import PanoramaParams, run_pipeline
from panorama_sift.image_processing import diagonal_mask, resize_keep_ratio
from panorama_sift.stitching import compute_canvas, compute_homographies_to_reference, crop_panorama
from panorama_sift.models import PanoramaError


def test_same_length_uploads_have_distinct_signatures():
    """Deux fichiers homonymes de même taille invalident le résultat précédent."""
    params = PanoramaParams()
    assert input_signature([("a.png", b"a")], params, {}) != input_signature(
        [("a.png", b"b")], params, {}
    )


def test_streamlit_initial_page():
    """La page démarre et attend au moins deux images avant de calculer."""
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not app.exception
    assert next(button for button in app.button if "Générer le panorama" in button.label).disabled


@pytest.mark.parametrize("params", [
    PanoramaParams(max_side=0),
    PanoramaParams(lowe_ratio=1.0),
    PanoramaParams(ransac_threshold=float("nan")),
    PanoramaParams(reference="inconnue"),
])
def test_invalid_settings_report_the_failed_step(params):
    """params ne doit pas déclencher le décodage si sa configuration est invalide."""
    result = run_pipeline([], params)
    assert result.error_step == "paramètres"
    assert result.error


def test_diagonal_mask_keeps_the_requested_side():
    """Les deux côtés se complètent et partagent les pixels de la diagonale."""
    above = diagonal_mask((5, 5), (0, 100, True))
    below = diagonal_mask((5, 5), (0, 100, False))
    assert (above | below).all()
    np.testing.assert_array_equal(above & below, np.eye(5, dtype=bool))


def test_extreme_resize_preserves_a_pixel_on_the_short_side():
    """Le calcul des dimensions ne doit jamais arrondir un côté à zéro."""
    assert resize_keep_ratio(np.zeros((1, 100, 3), np.uint8), 5).shape == (1, 5, 3)


def test_homography_chain_respects_direction():
    """La paire va vers la droite et s’inverse pour revenir vers la gauche."""
    shift = np.eye(3)
    shift[0, 2] = 10
    transforms = compute_homographies_to_reference([shift, shift], 1)
    assert [matrix[0, 2] for matrix in transforms] == [10, 0, -10]


def test_singular_homography_is_a_domain_error():
    """Une matrice non inversible produit une erreur du moteur."""
    with pytest.raises(PanoramaError, match="singulière"):
        compute_homographies_to_reference([np.zeros((3, 3))], 0)


def test_canvas_rejects_oversize_before_allocating():
    """La limite du canevas est vérifiée avant la fusion."""
    with pytest.raises(PanoramaError, match="démesuré"):
        compute_canvas([np.zeros((10, 10, 3))], [np.eye(3)], 99)


def test_inner_crop_checks_original_mask():
    """Un trou ignoré par le sous-échantillonnage ne se retrouve pas dans l’export."""
    mask = np.ones((30, 810), dtype=bool)
    mask[15, 400] = False
    _, (x0, y0, x1, y1) = crop_panorama(np.zeros((*mask.shape, 3)), mask, "interieur")
    assert x1 > x0 and y1 > y0
    assert mask[y0:y1, x0:x1].all()
