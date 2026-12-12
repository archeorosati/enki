# Enki – QGIS plugin (experimental)

Runs the Enki model on an area you draw in QGIS and lets you label the results
(Sì / No / Dubbio), so that verified false positives and true positives can be
collected to retrain the model.

## Install

1. Copy the `enki` folder into your QGIS plugins folder
   (QGIS: *Settings → User Profiles → Open Active Profile Folder → python/plugins*).
2. Create `enki/model/` and copy `model_enki/enki0_0.onnx` from this repository into it.
3. Install `onnxruntime` in the Python used by QGIS:
   - Windows: open *OSGeo4W Shell* and run `python -m pip install onnxruntime`
   - macOS: `/Applications/QGIS.app/Contents/MacOS/bin/python3 -m pip install onnxruntime`
     (the path can vary with the QGIS version)
   - Linux: `python3 -m pip install --user onnxruntime`
4. Restart QGIS and enable **Enki** in *Plugins → Manage and Install Plugins*.

The algorithms appear in the *Processing Toolbox* under **Enki**.

## Use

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

## Notes

- The ONNX model reproduces the published Keras scores (difference below 0.001 percentage
  points on the test images), with a resize identical to `tf.image.resize`.
- Enki was trained on high-resolution satellite tiles (about 0.1 m/px, 350 m per tile)
  of the Syria–Iraq region. With other sources, resolutions or regions the scores can change.
- The geomorphological filter used in the article (TPI > 2) is not applied.
- You are responsible for complying with the terms of use of the image layer you analyse.
- Please use the tool for research and heritage protection only.
