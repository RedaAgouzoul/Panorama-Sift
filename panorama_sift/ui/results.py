"""Onglets de diagnostic et export du panorama."""

import cv2
import numpy as np
import streamlit as st

from panorama_sift import PanoramaError, encode_image, load_image_from_bytes, resize_keep_ratio

def render_originals(result):
    """Affiche les images préparées dans result et leurs dimensions. Renvoie None."""
    st.caption("Images après chargement (et redimensionnement éventuel), dans l'ordre de traitement.")
    columns = st.columns(min(max(len(result.images), 1), 3))
    for position, prepared in enumerate(result.images):
        with columns[position % len(columns)]:
            height, width = prepared.bgr.shape[:2]
            show_image(prepared.bgr, f"{position + 1}. {prepared.name} — {width}×{height} px "
                                     f"(original : {prepared.original_size[0]}×{prepared.original_size[1]})")

def render_keypoints(result):
    """Affiche les points clés et leurs aperçus depuis result. Renvoie None."""
    with st.expander("💡 Qu'est-ce qu'un point clé SIFT ?"):
        st.markdown(
            "Un **point clé** est un petit détail de l'image (coin, tache, motif) que SIFT sait "
            "**retrouver même si l'image change d'échelle, tourne ou change de luminosité**. "
            "Sur le dessin : le **centre** du cercle est la position, le **rayon** l'échelle du détail, "
            "et le **trait** son orientation. Chaque point clé a un **descripteur** de 128 nombres qui "
            "décrit l'aspect de son voisinage."
        )
    st.caption("Pour rester lisible, seuls les 500 points clés les plus forts de chaque image sont dessinés.")
    columns = st.columns(min(max(len(result.keypoint_images), 1), 2))
    for position, keypoint_image in enumerate(result.keypoint_images):
        with columns[position % len(columns)]:
            show_image(keypoint_image,
                       f"Image {position + 1} : {len(result.features[position].keypoints)} points clés détectés")

def render_matches(result):
    """Affiche les correspondances et le diagnostic des paires de result. Renvoie None."""
    with st.expander("💡 Comment fonctionne l'appariement ?"):
        st.markdown(
            "Pour chaque point clé de l'image de gauche, **BFMatcher** cherche (par force brute) les "
            "**2 descripteurs les plus proches** dans l'image de droite (KNN, k=2). Le **ratio test de Lowe** "
            "garde la correspondance seulement si le meilleur candidat est **nettement** plus proche que le "
            "deuxième : sinon, le point est ambigu et on l'écarte."
        )
    if not result.pairs:
        st.info("Aucune paire n'a pu être traitée.")
    for pair in result.pairs:
        st.subheader(f"Image {pair.index_left + 1} ↔ Image {pair.index_right + 1}")
        columns = st.columns(3)
        columns[0].metric("Correspondances initiales", pair.nb_initial)
        columns[1].metric("Conservées (ratio test)", pair.nb_good)
        columns[2].metric("Inliers RANSAC", pair.nb_inliers)
        if pair.ok:
            st.success(pair.message)
        else:
            st.error(pair.message)
        if pair.matches_image is not None:
            show_image(pair.matches_image,
                       "Vert : correspondances cohérentes (inliers). Rouge : écartées par RANSAC. "
                       "Seules les meilleures lignes sont dessinées.")

def render_homography(result):
    """Affiche les matrices de result, par paire et vers le repère commun. Renvoie None."""
    with st.expander("💡 Homographie et RANSAC : de quoi parle-t-on ?", expanded=True):
        st.markdown(
            "Une **homographie** est une matrice 3×3 qui indique comment déformer une image "
            "(translation, rotation, échelle, perspective) pour qu'elle se superpose à une autre. "
            "Elle est calculée à partir des points appariés. Comme certains appariements sont faux, "
            "**RANSAC** tire au hasard de petits groupes de 4 correspondances, calcule une homographie, "
            "compte combien d'autres correspondances sont d'accord (**inliers**) et garde la meilleure. "
            "Les correspondances en désaccord (**outliers**) sont ignorées."
        )
    valid_pairs = [pair for pair in result.pairs if pair.homography is not None]
    if not valid_pairs:
        st.info("Aucune homographie n'a pu être calculée.")
    for pair in valid_pairs:
        st.markdown(f"**Image {pair.index_left + 1} → Image {pair.index_right + 1}** : "
                    f"{pair.nb_inliers} inliers sur {pair.nb_good} correspondances conservées "
                    f"({pair.nb_inliers / max(pair.nb_good, 1):.0%})")
        with st.expander("Détails techniques : matrice d'homographie 3×3"):
            st.code(format_matrix(pair.homography), language="text")
    if result.homographies_to_reference:
        st.markdown(f"**Image de référence : image {result.reference_index + 1}** "
                    "(les autres images sont alignées sur elle).")
        with st.expander("Détails techniques : homographie de chaque image vers l'image de référence"):
            for position, homography in enumerate(result.homographies_to_reference):
                st.text(f"Image {position + 1} → référence")
                st.code(format_matrix(homography), language="text")

def render_final(result, params):
    """Affiche result, son export et les réglages params associés. Renvoie None."""
    if result.panorama is None:
        st.info("Le panorama n'a pas pu être généré (voir le message d'erreur ci-dessus).")
    else:
        show_image(result.panorama, "Panorama final")

        download_columns = st.columns(2)
        download_columns[0].download_button(
            "⬇️ Télécharger en PNG (sans perte)", data=encode_image(result.panorama, ".png"),
            file_name="panorama.png", mime="image/png")
        download_columns[1].download_button(
            "⬇️ Télécharger en JPEG (plus léger)", data=encode_image(result.panorama, ".jpg"),
            file_name="panorama.jpg", mime="image/jpeg")

        st.subheader("Comparaison avec les images originales")
        comparison_columns = st.columns(len(result.images))
        for position, prepared in enumerate(result.images):
            with comparison_columns[position]:
                show_image(prepared.bgr, f"Image {position + 1}")

        with st.expander("📋 Informations sur le traitement"):
            canvas_width, canvas_height = result.canvas_size
            crop_x0, crop_y0, crop_x1, crop_y1 = result.crop_box
            st.markdown(
                f"- Images assemblées : **{len(result.images)}** (image de référence : n°{result.reference_index + 1})\n"
                f"- Canevas avant recadrage : **{canvas_width} × {canvas_height}** px\n"
                f"- Zone conservée après recadrage : x de {crop_x0} à {crop_x1}, y de {crop_y0} à {crop_y1}\n"
                f"- Taille finale : **{crop_x1 - crop_x0} × {crop_y1 - crop_y0}** px\n"
                f"- Paramètres : ratio de Lowe = {params.lowe_ratio}, seuil RANSAC = {params.ransac_threshold} px, "
                f"taille max = {params.max_side} px"
            )
            st.markdown("**Durée par étape :**")
            for step_name, seconds in result.durations.items():
                st.markdown(f"- {step_name} : {seconds:.2f} s")

def render_results(result, params, stale):
    """Affiche le résultat et ses diagnostics. params décrit le calcul, stale indique un résultat périmé. Renvoie None."""
    st.divider()
    st.header("2️⃣ Résultats")

    if stale:
        st.warning("Les images ou les paramètres ont changé depuis le dernier calcul : "
                   "cliquez sur « Générer le panorama » pour mettre à jour.")

    # --- Message global de succès ou d'erreur ---
    if result.error:
        st.error(f"❌ Échec à l'étape « {result.error_step} » : {result.error}")
        st.caption("Les étapes réussies avant l'erreur restent consultables dans les onglets ci-dessous "
                   "pour vous aider à comprendre le problème.")
    else:
        panorama_height, panorama_width = result.panorama.shape[:2]
        st.success(f"✅ Panorama généré avec succès : {panorama_width} × {panorama_height} pixels, "
                   f"à partir de {len(result.images)} images.")

    # --- Informations principales sur le traitement ---
    if result.images:
        metric_columns = st.columns(4)
        metric_columns[0].metric("Images traitées", len(result.images))
        metric_columns[1].metric("Points clés SIFT (total)", sum(len(f.keypoints) for f in result.features))
        if result.pairs:
            metric_columns[2].metric("Inliers RANSAC (total)", sum(p.nb_inliers for p in result.pairs))
        if result.durations:
            metric_columns[3].metric("Durée totale", f"{sum(result.durations.values()):.2f} s")

    tab_originals, tab_keypoints, tab_matches, tab_homography, tab_final = st.tabs([
        "🖼️ Images originales", "🔑 Points clés SIFT", "🔗 Correspondances",
        "📐 Homographie (RANSAC)", "🏞️ Panorama final"])
    with tab_originals:
        render_originals(result)
    with tab_keypoints:
        render_keypoints(result)
    with tab_matches:
        render_matches(result)
    with tab_homography:
        render_homography(result)
    with tab_final:
        render_final(result, params)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convertit le tableau image_bgr d’OpenCV et renvoie un tableau RGB."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def show_image(image_bgr: np.ndarray, caption: str = "") -> None:
    """Affiche image_bgr avec caption. Renvoie None."""
    rgb = bgr_to_rgb(image_bgr)
    try:
        st.image(rgb, caption=caption, width="stretch")
    except Exception:
        st.image(rgb, caption=caption, use_container_width=True)


@st.cache_data(show_spinner=False)
def make_preview(content: bytes, name: str):
    """Crée une miniature RGB à partir des octets content et du nom name (mise en cache
    à chaque interaction). Renvoie (image_rgb, None) ou (None, message_d_erreur)."""
    try:
        image_bgr = load_image_from_bytes(content, name)
    except PanoramaError as error:
        return None, str(error)
    return bgr_to_rgb(resize_keep_ratio(image_bgr, 600)), None

def format_matrix(matrix: np.ndarray) -> str:
    """Formate le tableau matrix et renvoie sa représentation textuelle."""
    return np.array2string(matrix, precision=5, suppress_small=True, floatmode="fixed")
