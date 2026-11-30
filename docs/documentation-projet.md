# Documentation de Panorama SIFT

Panorama SIFT assemble localement des images voisines avec des zones communes. Streamlit sert à importer les fichiers, régler le traitement, inspecter les étapes et télécharger le résultat. Le moteur Python s’utilise aussi sans interface.

## Installation

Depuis la racine, avec Python 3.10 ou ultérieur et un environnement virtuel actif.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m pytest -q
```

## Architecture

```mermaid
flowchart LR
    app["app.py"] --> controls["Import et réglages"]
    app --> pipeline["run_pipeline"]
    pipeline --> preparation["Décodage et masques"]
    pipeline --> features["Détection SIFT"]
    pipeline --> pairs["Paires et homographies"]
    pipeline --> stitch["Assemblage"]
    pipeline --> result["PipelineResult"]
    result --> tabs["Onglets et export"]
```

Le moteur reçoit des couples (nom, octets). Un `PreparedImage` contient une image BGR, le masque de pixels utilisables et sa taille d’origine. `FeatureSet` associe les points clés et leurs descripteurs. `PairResult` rassemble les compteurs, l’homographie et les diagnostics d’une paire. `PipelineResult` rassemble l’ensemble, avec l’image finale ou l’étape et le message d’erreur. Les états de session et les effets d’affichage sont dans l’interface.

## Pipeline de bout en bout

1. **Import et préparation.** Les fichiers sont traités dans l’ordre choisi. Pillow décode les octets et applique l’orientation EXIF. Le canal alpha, la détection de zones uniformes aux coins ou la découpe diagonale définissent les pixels valides. Une découpe manuelle se combine avec l’alpha quand il existe. L’image est réduite en gardant ses proportions et le masque redimensionné au plus proche voisin.
2. **SIFT.** Sur l’image en niveaux de gris, SIFT recherche des extrema à plusieurs échelles et attribue une orientation à chaque point. Son descripteur de 128 valeurs résume les orientations des gradients autour du point. Le masque limite les centres autorisés et réduit l’influence du fond ajouté.
3. **BFMatcher et Lowe.** Pour chaque descripteur de gauche, BFMatcher cherche les deux voisins les plus proches dans l’image de droite avec la distance euclidienne. On garde le premier si `d1 < ratio × d2`. Avec 0,75, 30 et 60 passent, 48 et 60 échouent. On compare les paires consécutives, ce qui rend l’ordre important.
4. **Homographie et RANSAC.** Une homographie 3×3 projette un point en coordonnées homogènes avant division par la troisième coordonnée. RANSAC échantillonne des correspondances, cherche une transformation soutenue par suffisamment de points puis obtient les inliers à partir de l’erreur de reprojection. Un modèle est refusé si les seuils ou le contrôle du quadrilatère échouent.
5. **Repère commun et canevas.** Les matrices des paires vont de gauche à droite. Les images à gauche de la référence composent les matrices directes. Celles à droite utilisent les inverses. La référence conserve l’identité. On projette les coins pour dimensionner le canevas et le translater vers des coordonnées positives.
6. **Fusion et recadrage.** Chaque image et son masque sont projetés avec `warpPerspective`. Le masque projeté est légèrement érodé pour réduire les liserés. Le poids dépend de la distance au bord valide. La somme des couleurs pondérées est divisée par la somme des poids. Le recadrage conserve le canevas complet, le rectangle englobant ou un rectangle intérieur vérifié sur le masque d’origine.
7. **Résultat.** Les onglets montrent les images préparées, les points, les paires, les matrices et le panorama. Les étapes disponibles restent consultables après une erreur connue. L’export encode le tableau BGR en PNG ou JPEG.

## Paramètres

| Réglage | Défaut | Effet |
|---|---|---|
| Taille maximale | 1000 px | Limite le grand côté avant SIFT |
| Ratio de Lowe | 0,75 | Une valeur plus basse filtre davantage |
| Seuil RANSAC | 4 px | Tolérance sur les images redimensionnées |
| Référence | Centrale | Choisit le repère de projection |
| Recadrage | Rectangle englobant | Retire les marges extérieures vides |
| Tri | Désactivé | Permet de trier les photos par nom |
| Découpe diagonale | Automatique | Permet de choisir le côté gardé et la hauteur de la ligne aux deux bords |

L’API expose aussi les minimums de 12 correspondances, 10 inliers et 25 % d’inliers, ainsi qu’une limite de canevas de 25 millions de pixels.

## Carte des fonctions

| Module | Fonctions et interactions |
|---|---|
| `app.py` | `main` lance les composants et gère la session. `reset_everything` vide le résultat et change la clé d’import. `input_signature` compare les contenus et réglages. `generate` transmet la progression du moteur à Streamlit. |
| `ui/controls.py` | `apply_theme` configure la page et ses styles. `render_settings` produit la configuration et l’option de tri. `render_upload` retourne les fichiers ordonnés. `render_previews` appelle `make_preview`. `render_diagonal_crops` retourne les découpes par indice. |
| `ui/results.py` | `bgr_to_rgb` convertit les pixels, `show_image` les affiche, `make_preview` prépare et met en cache la miniature, `format_matrix` texte les coefficients pour l’onglet géométrique. `render_results` affiche le statut et les métriques, puis appelle `render_originals`, `render_keypoints`, `render_matches`, `render_homography` et `render_final`. Le dernier encode les téléchargements. |
| `pipeline.py` | `validate_params` vérifie les réglages. `run_pipeline` mesure les étapes et pilote la progression. `detect_all_features` et `match_adjacent_images` ajoutent les diagnostics au résultat transmis à l’interface. |
| `image_processing.py` | `_load_image_and_mask` décode et construit le masque. `load_image_from_bytes` expose le BGR. `resize_keep_ratio` ajuste les dimensions. `prepare_images` assemble les objets d’entrée. `encode_image` produit les octets téléchargeables. `_triangular_padding_mask` analyse les composantes claires et sombres. `_has_diagonal_edge` contrôle la forme de leur frontière. `diagonal_mask` calcule le demi-plan du réglage manuel. `detect_sift_features` calcule points et descripteurs. `draw_keypoints_image` dessine jusqu’à 500 points par défaut. |
| `matching.py` | `match_descriptors` filtre les voisins. `match_pair` orchestre estimation et diagnostic. `draw_matches_image` trace les liens retenus et rejetés. `estimate_homography` estime et contrôle le support du modèle. `is_homography_plausible` valide la projection, sa convexité et son aire. |
| `stitching.py` | `compute_homographies_to_reference` compose les matrices. `compute_canvas` retourne la translation et les dimensions avant fusion. `assemble_panorama` coordonne géométrie, fusion et recadrage. `blend_images` retourne le panorama et son masque de couverture. `largest_inner_rectangle` exploite les hauteurs de pixels valides par colonne avec une pile. `crop_panorama` choisit la zone et renvoie l’image et ses bornes exclusives à droite et en bas. |



## Tests et limites

`tests/test_pipeline.py` couvre les cinq couples fournis, le manque de texture, les fichiers invalides, les masques alpha, noirs et blancs, et la découpe manuelle. `tests/test_modules.py` vérifie les réglages, la direction des matrices, la taille du canevas, le recadrage, le redimensionnement extrême et le démarrage de Streamlit.

Les sept scénarios PNG sont disponibles dans [les exemples](../examples/README.md). Importez les fichiers d’un même dossier dans l’ordre A, B, puis C si présent. Le cas à faible chevauchement reste assemblable quand ses correspondances satisfont les seuils du moteur.

La projection plane convient aux scènes planes ou aux rotations de caméra. La parallaxe, les objets en mouvement et les motifs répétitifs peuvent causer des erreurs ou des doublons. La composition accumule les erreurs sur une longue série. Les fonds opaques peuvent être ambigus et nécessiter une découpe manuelle. La fusion ne compense pas l’exposition et ne recrée pas les pixels absents. Le rectangle intérieur privilégie la rapidité quand le candidat réduit est entièrement couvert, puis utilise le masque d’origine si ce candidat échoue.

