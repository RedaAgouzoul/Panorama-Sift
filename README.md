# Panorama SIFT

Panorama SIFT assemble des images qui se chevauchent en un panorama téléchargeable. L’application Streamlit s’exécute localement et permet d’inspecter les points SIFT, les correspondances et les homographies avant d’exporter le résultat en PNG ou JPEG.

## Démarrage rapide

Depuis la racine du projet, avec Python 3.10 à 3.13.

**Linux et macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Premier essai

1. Ouvrez l’adresse affichée par Streamlit, généralement `http://localhost:8501`.
2. Importez les fichiers A et B du dossier [01_verticale](examples/jeux-de-test/01_verticale), dans cet ordre.
3. Cliquez sur **Générer le panorama**. Consultez les onglets de diagnostic et téléchargez le résultat.

Le [jeu d’images fourni](examples/README.md) réunit cinq couples, une série de trois vues à importer dans l’ordre A, B, C et un couple à faible chevauchement. Avec vos propres photos, visez 30 à 50 % de chevauchement entre les vues consécutives.

## Fonctionnement

```text
Import → préparation et masques → SIFT → BFMatcher et Lowe
       → homographies avec RANSAC → projection, fusion et recadrage → export
```

L’image centrale sert de repère par défaut. Les réglages permettent d’ajuster la résolution de travail, les seuils d’appariement et le recadrage. Le moteur tient compte de la transparence et propose une découpe diagonale manuelle pour les fonds opaques difficiles à détecter. Les objets mobiles, la parallaxe et les écarts d’exposition peuvent rester visibles dans le panorama.

## Tests

```bash
python -m pytest -q
```

La suite couvre les sept dossiers d’images, les fichiers illisibles, les cas limites de géométrie et de recadrage, les masques et le démarrage de Streamlit. Les images nécessaires sont déjà fournies dans le projet.

## Organisation

| Élément | Rôle |
|---|---|
| `app.py` | Lance l’application et gère la session |
| `panorama_sift/` | Préparation, SIFT, appariement, assemblage et composants Streamlit |
| `examples/jeux-de-test/` | Jeux d’images pour les essais manuels et automatisés |
| `tests/` | Tests unitaires et de bout en bout |
| `docs/` | Documentation du pipeline et des fonctions |

Pour approfondir, consultez la [documentation du projet](docs/documentation-projet.md) et les [conseils de prise de vue](examples/conseils-prise-photos.md).

## Membres du groupe

- ABBA Badereddine
- AGOUZOUL Mohamed Reda
- BAROUDI Yassine
- BITY Hiba
- ELKHALFI Imane

## Licence

Ce projet est distribué sous licence [MIT](LICENSE).
