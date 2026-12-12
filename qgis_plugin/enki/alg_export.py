import csv
import os
import shutil

from qgis.core import (
    QgsProcessing, QgsProcessingAlgorithm, QgsProcessingException,
    QgsProcessingParameterFile, QgsProcessingParameterFolderDestination,
    QgsProcessingParameterVectorLayer,
)

from .compat import FILE_FOLDER, VECTOR_POLYGON

FOLDERS = {"Sì": "Positive", "No": "Negative", "Dubbio": "Dubbio"}


class EnkiExport(QgsProcessingAlgorithm):
    INPUT, TILES, OUTPUT = "INPUT", "TILES", "OUTPUT"

    def name(self):
        return "export_labels"

    def displayName(self):
        return "Enki - esporta le etichette per il riaddestramento"

    def shortHelpString(self):
        return (
            "Copia le tile etichettate nelle cartelle Positive (Sì), Negative (No) "
            "e Dubbio, e scrive labels.csv. Le tile senza etichetta sono ignorate. "
            "Le tile in Dubbio non vanno usate per l'addestramento."
        )

    def createInstance(self):
        return EnkiExport()

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterVectorLayer(
            self.INPUT, "Layer delle celle Enki", [VECTOR_POLYGON]))
        self.addParameter(QgsProcessingParameterFile(
            self.TILES, "Cartella delle tile", behavior=FILE_FOLDER))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT, "Cartella di destinazione"))

    def processAlgorithm(self, parameters, context, feedback):
        lyr = self.parameterAsVectorLayer(parameters, self.INPUT, context)
        tiles = self.parameterAsFile(parameters, self.TILES, context)
        out = self.parameterAsString(parameters, self.OUTPUT, context)
        for name in ("id", "score", "etichetta"):
            if lyr.fields().indexOf(name) < 0:
                raise QgsProcessingException("Manca il campo '%s'." % name)
        for d in FOLDERS.values():
            os.makedirs(os.path.join(out, d), exist_ok=True)
        rows, missing = [], 0
        for f in lyr.getFeatures():
            lab = f["etichetta"]
            if lab not in FOLDERS:
                continue
            src = os.path.join(tiles, "%d.png" % f["id"])
            if not os.path.isfile(src):
                missing += 1
                continue
            shutil.copy2(src, os.path.join(out, FOLDERS[lab], os.path.basename(src)))
            rows.append([f["id"], f["score"], lab])
        with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "score", "etichetta"])
            w.writerows(rows)
        feedback.pushInfo("Tile copiate: %d; tile mancanti: %d." % (len(rows), missing))
        return {self.OUTPUT: out}
