"""Point d’entrée Streamlit de Panorama SIFT."""

from hashlib import sha256

import streamlit as st

from panorama_sift import run_pipeline
from panorama_sift.ui.controls import (
    apply_theme, render_diagonal_crops, render_previews, render_settings, render_upload,
)
from panorama_sift.ui.results import render_results

def reset_everything() -> None:
    """Efface les résultats et vide la zone d'import (en changeant sa clé)."""
    st.session_state["result"] = None
    st.session_state["signature"] = None
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1

def input_signature(files, params, crops):
    """Identifie les fichiers (nom et octets), les paramètres et les découpes. Renvoie une empreinte comparable."""
    return (tuple((name, sha256(content).digest()) for name, content in files),
            params, tuple(sorted(crops.items())))

def generate(files, params, crops):
    """Lance le moteur avec les fichiers, paramètres et découpes. Affiche la progression et renvoie PipelineResult."""
    bar = st.progress(0.0, text="Démarrage…")
    try:
        return run_pipeline(files, params, progress=lambda value, label: bar.progress(value, text=label),
                            diagonal_crops=crops)
    finally:
        bar.empty()

def main():
    """Construit la page Streamlit et gère le cycle import, calcul, affichage. Renvoie None."""
    apply_theme()
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("signature", None)
    st.session_state.setdefault("uploader_key", 0)

    st.title("🏞️ Panorama d'images par appariement SIFT")
    st.markdown(
        "Cette application assemble plusieurs photographies qui se chevauchent en un **panorama**. "
        "Elle utilise uniquement des méthodes classiques de vision par ordinateur : "
        "**SIFT** (points clés) → **BFMatcher + ratio test de Lowe** (appariement) → "
        "**homographie + RANSAC** (alignement) → **fusion** des images."
    )
    params, sort_by_name = render_settings(reset_everything)
    key = st.session_state["uploader_key"]
    files = render_upload(sort_by_name, key)
    render_previews(files)
    crops = render_diagonal_crops(files, key)
    signature = input_signature(files, params, crops)
    if len(files) == 1:
        st.warning("Une seule image importée : ajoutez-en au moins une autre pour créer un panorama.")
    if st.button("🚀 Générer le panorama", type="primary", disabled=len(files) < 2):
        st.session_state["result"] = generate(files, params, crops)
        st.session_state["signature"] = signature

    result = st.session_state["result"]
    if result is None:
        st.caption("Importez vos images puis cliquez sur « Générer le panorama ».")
    else:
        previous = st.session_state["signature"]
        render_results(result, previous[1] if previous else params, previous != signature)

if __name__ == "__main__":
    main()
