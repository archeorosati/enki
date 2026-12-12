# Enki – QGIS plugin (experimental)

<img src="enki/icon_256.png" width="96" alt="𒀭𒂗𒆠 Enki in Sumerian cuneiform">

The icon writes the name of the god Enki in Sumerian cuneiform: 𒀭𒂗𒆠 (dEn-ki).

Runs the Enki model on an area you draw in QGIS and lets you label the results
(Sì / No / Dubbio), so that verified false positives and true positives can be
collected to retrain the model.

## Install

1. In QGIS: *Plugins → Manage and Install Plugins → Install from ZIP*, and choose the plugin ZIP
   (it contains the model in `enki/model/`). To install from this repository instead, copy the
   `enki` folder into the QGIS plugins folder and put `model_enki/enki0_0.onnx` in `enki/model/`.
2. On first run the plugin asks to install the Python package `onnxruntime`; accept, then restart QGIS.
   On QGIS 3 (numpy 1.x) numpy is kept below version 2, so that other parts of QGIS keep working;
   on QGIS 4 the latest versions are installed.

Manual install, if the automatic one fails (replace the path with your QGIS):
- macOS: `/Applications/QGIS-LTR.app/Contents/MacOS/bin/python3 -m pip install onnxruntime "numpy<2"`
  (on QGIS 4 leave out `"numpy<2"`)
- Windows: in the *OSGeo4W Shell*, `python -m pip install onnxruntime "numpy<2"`
- Linux: `python3 -m pip install --user onnxruntime`

Works with QGIS 3.22 or later, including QGIS 4 (Qt6).

## Use

Quickest way: click the **Enki** button in the toolbar, drag a rectangle on the map, choose the
image layer in the dialog that opens and run. Areas drawn in degrees or Web Mercator are
reprojected to the right UTM zone automatically.


**Enki – riconosci tell in un'area**

- *Area*: a polygon layer in a projected CRS in metres (e.g. UTM), at most 10 km² by default.
- *Layer immagine*: any image layer loaded in QGIS (satellite, orthophoto…).
- Output: 350 m cells with `score` (%), `classe` (positivo ≥ 99%, da verificare 98–99%, negativo)
  and an empty `etichetta` field with a Sì / No / Dubbio drop-down.
- Optionally saves each cell as a 350×350 PNG tile for later labelling.

Save the output to a GeoPackage, edit the `etichetta` field, then run:

**Enki – esporta le etichette per il riaddestramento**

Copies the labelled tiles into `Positive/`, `Negative/` and `Dubbio/` and writes `labels.csv`.
Do not use the `Dubbio` tiles for training.

**Enki – smista le tile con i siti noti**

Sorts the tiles of a run into four folders using known sites (e.g. ANE):
`Positivi_ANE` (within 250 m of a site), `Zona_grigia` (250–700 m, left out of training),
`Da_verificare` (score ≥ 99% farther than 700 m: possible false positives or unrecorded sites,
to be checked by hand) and `Negativi` (score < 50% farther than 700 m, random sample, one per
positive by default). Distances and thresholds are parameters; `smistamento.csv` records each cell.

The same sorting runs automatically at the end of **riconosci tell** if a layer of known sites is chosen
in its dialog: the tiles are then saved (in the chosen folder, or a temporary one) and sorted into
`<tiles>/smistamento/`.

Tiles are named `<date>_<time>_<cell>.png` (field `tile`), so several runs can share the same
folder: each run adds its tiles and its own `smistamento_<date>_<time>.csv` without overwriting.

## Notes

- The ONNX model reproduces the published Keras scores (difference below 0.001 percentage
  points on the test images), with a resize identical to `tf.image.resize`.
- Enki was trained on high-resolution satellite tiles (about 0.1 m/px, 350 m per tile)
  of the Syria–Iraq region. With other sources, resolutions or regions the scores can change.
- The geomorphological filter used in the article (TPI > 2) is not applied.
- You are responsible for complying with the terms of use of the image layer you analyse.
- Please use the tool for research and heritage protection only.
