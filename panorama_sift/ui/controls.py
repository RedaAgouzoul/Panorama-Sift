"""Widgets de configuration et d’import."""

import streamlit as st

from panorama_sift import PanoramaParams
from .results import make_preview

EXTENSIONS_ACCEPTEES = ["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"]

def render_settings(on_reset):
    """Affiche les réglages. on_reset vide la session. Renvoie (paramètres, tri par nom)."""
    with st.sidebar:
        st.header("⚙️ Paramètres")
        st.caption("Les valeurs par défaut conviennent à la plupart des photos.")
        max_side = st.slider("Taille maximale des images (px)", 500, 2000, 1000, 100,
                             help="Les images plus grandes sont réduites (ratio conservé). "
                                  "Plus petit = plus rapide ; plus grand = plus précis.")
        lowe_ratio = st.slider("Ratio test de Lowe", 0.60, 0.90, 0.75, 0.01,
                               help="Plus bas = appariements plus stricts (moins nombreux mais plus sûrs).")
        ransac_threshold = st.slider("Seuil RANSAC (px)", 1.0, 10.0, 4.0, 0.5,
                                     help="Erreur maximale (en pixels) pour qu'une correspondance soit un inlier.")
        reference_label = st.radio("Image de référence", ["Image centrale (recommandé)", "Première image"],
                                   help="L'image de référence reste non déformée ; les autres sont alignées sur elle. "
                                        "Choisir l'image centrale réduit les déformations.")
        crop_label = st.radio(
            "Recadrage du panorama",
            ["Retirer les marges noires (sans rien couper)", "Rectangle maximal (sans aucun bord noir)", "Aucun recadrage"],
            help="« Rectangle maximal » donne un résultat plus propre mais supprime une partie du contenu.")
        sort_by_name = st.checkbox("Trier les images par nom de fichier", value=False,
                                   help="Utile si l'ordre d'import n'est pas celui de la prise de vue "
                                        "(ex. 01_gauche.jpg, 02_milieu.jpg, 03_droite.jpg).")
        st.divider()
        st.button("🔄 Réinitialiser / recommencer", on_click=on_reset)

    params = PanoramaParams(
        max_side=max_side,
        lowe_ratio=lowe_ratio,
        ransac_threshold=ransac_threshold,
        reference="centre" if reference_label.startswith("Image centrale") else "premiere",
        crop_mode={"Retirer": "bbox", "Rectangle": "interieur", "Aucun": "aucun"}[crop_label.split()[0]],
    )
    return params, sort_by_name

def render_upload(sort_by_name, uploader_key):
    """Affiche l’import. sort_by_name active le tri et uploader_key identifie le widget. Renvoie les couples nom et octets."""
    st.header("1️⃣ Import des images")
    st.info(
        "Importez **au minimum 2 images**, **dans l'ordre de gauche à droite** de la scène. "
        "Chaque image doit montrer environ **30 à 50 % de la scène de la précédente**."
    )
    uploaded_files = st.file_uploader(
        "Choisissez vos photos (PNG, JPG, JPEG, BMP, WEBP, TIF)",
        type=EXTENSIONS_ACCEPTEES,
        accept_multiple_files=True,
        key=f"uploader_{uploader_key}",
    )

    files_payload = []  # liste de (nom, octets)
    if uploaded_files:
        files_payload = [(f.name, f.getvalue()) for f in uploaded_files]
        if sort_by_name:
            files_payload.sort(key=lambda item: item[0].lower())
    return files_payload

def render_previews(files_payload):
    """Affiche les aperçus des couples nom et octets. Renvoie None."""
    if files_payload:
        st.subheader("Aperçu dans l'ordre de traitement")
        preview_columns = st.columns(min(len(files_payload), 4))
        for position, (name, content) in enumerate(files_payload):
            with preview_columns[position % len(preview_columns)]:
                preview_rgb, preview_error = make_preview(content, name)
                if preview_error:
                    st.error(f"{position + 1}. {preview_error}")
                else:
                    st.image(preview_rgb, caption=f"{position + 1}. {name}")

def render_diagonal_crops(files_payload, uploader_key):
    """Affiche la découpe pour chaque fichier. uploader_key identifie la session. Renvoie les découpes indexées."""
    diagonal_crops = {}
    if files_payload:
        with st.expander("Découpe diagonale des images"):
            st.caption("Position de la diagonale en pourcentage depuis le haut. "
                       "0 = haut, 100 = bas. Les valeurs hors de cette plage prolongent la ligne.")
            for index, (name, _) in enumerate(files_payload):
                key = f"diagonale_{uploader_key}_{index}_{name}"
                side = st.selectbox(
                    f"Image {index + 1} · {name}",
                    ["Automatique", "Garder au-dessus", "Garder en dessous"],
                    key=key,
                )
                if side != "Automatique":
                    left = st.slider("Hauteur au bord gauche (%)", -50, 150, 0, key=f"{key}_left")
                    right = st.slider("Hauteur au bord droit (%)", -50, 150, 100, key=f"{key}_right")
                    diagonal_crops[index] = (left, right, side == "Garder au-dessus")
    return diagonal_crops


def apply_theme():
    """Configure la disposition et les styles essentiels. Renvoie None."""
    st.set_page_config(page_title="Panorama SIFT", page_icon="🏞️", layout="wide")
    st.markdown(
        """<style>
        .stApp { background: #f8fafc; color: #0f172a; }
        .block-container { max-width: 1240px; }
        [data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e2e8f0; }
        [data-testid="stFileUploaderDropzone"], [data-testid="stMetric"] {
            background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
        }
        [data-testid="stMetric"] { padding: 1rem; }
        .stButton > button[kind="primary"]:enabled {
            background: #2563eb; border-color: #2563eb; color: #fff;
        }
        </style>""",
        unsafe_allow_html=True,
    )
