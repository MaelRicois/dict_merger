# DICT Merger

Application web Next.js pour importer des PDF DICT (plans de réseaux), les convertir en calques et les superposer sur une carte interactive MapLibre GL.

## Fonctionnalités MVP

- Carte plein écran MapLibre (fond **Satellite ESRI** ou **OSM**)
- Import multi-fichiers PDF via glisser-déposer (`pdfjs-dist`)
- Panneau de calques : liste, opacité, visibilité, suppression
- Géoréférencement manuel : position (lng/lat), échelle, rotation
- Clic droit sur la carte pour placer le centre du calque sélectionné

## Démarrage

```bash
npm install
npm run dev
```

Ouvrir [http://localhost:3000](http://localhost:3000).

## Stack

- Next.js (App Router) + TypeScript + Tailwind CSS
- MapLibre GL
- pdfjs-dist
- react-dropzone

## Script Python — extraction des plans DICT / Enedis

Extrait les dalles Enedis (pages 9–14) : PNG 300 DPI sans légende + JSON des points PR WGS84.

```bash
cd scripts
py -m pip install -r requirements.txt
py extract_dict_plans.py "chemin/vers/Reponse_ENEDIS....pdf" -o ./export_enedis
```

Options : `--page-start 9 --page-end 14`, `--crop-left 0.22`, `--crop-bottom 0.08`, `--dpi 300`.

## Assemblage des dalles

```bash
py assemble_dict_plans.py -i ../export
py assemble_dict_plans.py -i ../export --mpp 0.05
```

Sorties dans `export/` :
- `plan_de_synthese_assemble.png`
- `plan_de_synthese_assemble.json` (bounds + `maplibre_coordinates`)
- `plan_de_synthese_assemble.pgw`
- GeoTIFF si `rasterio` est installé
