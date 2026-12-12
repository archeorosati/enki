"""Sort Enki tiles into training folders using known sites (e.g. ANE).

Criteria are fixed before looking at the results; distances and thresholds
are parameters:
  Positivi_ANE   cell within R_POS of a known site            -> training (positive)
  Zona_grigia    cell between R_POS and R_GRAY of a site      -> excluded
  Da_verificare  score >= POS_THR and farther than R_GRAY     -> human check first
  Negativi       score <  NEG_THR and farther than R_GRAY     -> random sample, training
Cells farther than R_GRAY with NEG_THR <= score < POS_THR are left out.
"""
import csv
import os
import random
import shutil


def tile_file(feat, folder):
    """Tile of a cell: the 'tile' field if present, else <id>.png (older runs)."""
    names = feat.fields().names()
    if "tile" in names and feat["tile"]:
        return os.path.join(folder, str(feat["tile"]))
    return os.path.join(folder, "%d.png" % feat["id"])

from qgis.core import (
    QgsCoordinateTransform, QgsGeometry, QgsProcessingAlgorithm,
    QgsProcessingException, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFile, QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber, QgsProcessingParameterVectorLayer,
    QgsSpatialIndex,
)

from .compat import FILE_FOLDER, NUM_DOUBLE, NUM_INT, VECTOR_POLYGON

FOLDERS = ("Positivi_ANE", "Zona_grigia", "Da_verificare", "Negativi")


class EnkiSort(QgsProcessingAlgorithm):
    CELLS, TILES, SITES, R_POS, R_GRAY, POS_THR, NEG_THR, NEG_RATIO, SEED, OUTPUT = (
        "CELLS", "TILES", "SITES", "R_POS", "R_GRAY", "POS_THR", "NEG_THR",
        "NEG_RATIO", "SEED", "OUTPUT")

    def name(self):
        return "sort_known_sites"

    def displayName(self):
        return "Enki - smista le tile con i siti noti"

    def shortHelpString(self):
        return (
            "Smista le tile di un'analisi Enki in quattro cartelle usando i siti noti "
            "(per esempio ANE):\n"
            "- Positivi_ANE: celle entro la distanza dei positivi da un sito;\n"
            "- Zona_grigia: celle tra le due distanze, escluse dall'addestramento;\n"
            "- Da_verificare: punteggio alto lontano dai siti noti, possibili falsi "
            "positivi ma anche siti non catalogati: vanno controllati a mano;\n"
            "- Negativi: punteggio basso lontano dai siti, campione casuale.\n"
            "Scrive anche smistamento.csv con cella, punteggio, distanza e cartella."
        )

    def createInstance(self):
        return EnkiSort()

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterVectorLayer(
            self.CELLS, "Layer delle celle Enki", [VECTOR_POLYGON]))
        self.addParameter(QgsProcessingParameterFile(
            self.TILES, "Cartella delle tile", behavior=FILE_FOLDER))
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.SITES, "Siti noti (es. ANE)"))
        self.addParameter(QgsProcessingParameterNumber(
            self.R_POS, "Distanza dei positivi dal sito (m)", NUM_DOUBLE, 250.0, minValue=0))
        self.addParameter(QgsProcessingParameterNumber(
            self.R_GRAY, "Limite della zona grigia (m)", NUM_DOUBLE, 700.0, minValue=0))
        self.addParameter(QgsProcessingParameterNumber(
            self.POS_THR, "Soglia dei positivi presunti (%)", NUM_DOUBLE, 99.0, minValue=0, maxValue=100))
        self.addParameter(QgsProcessingParameterNumber(
            self.NEG_THR, "Soglia dei negativi (%)", NUM_DOUBLE, 50.0, minValue=0, maxValue=100))
        self.addParameter(QgsProcessingParameterNumber(
            self.NEG_RATIO, "Negativi per ogni positivo (0 = tutti)", NUM_DOUBLE, 1.0, minValue=0))
        self.addParameter(QgsProcessingParameterNumber(
            self.SEED, "Seme casuale (per ripetere lo stesso campione)", NUM_INT, 42))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT, "Cartella di destinazione"))

    def processAlgorithm(self, parameters, context, feedback):
        cells = self.parameterAsVectorLayer(parameters, self.CELLS, context)
        tiles = self.parameterAsFile(parameters, self.TILES, context)
        sites = self.parameterAsSource(parameters, self.SITES, context)
        r_pos = self.parameterAsDouble(parameters, self.R_POS, context)
        r_gray = self.parameterAsDouble(parameters, self.R_GRAY, context)
        pos_thr = self.parameterAsDouble(parameters, self.POS_THR, context)
        neg_thr = self.parameterAsDouble(parameters, self.NEG_THR, context)
        ratio = self.parameterAsDouble(parameters, self.NEG_RATIO, context)
        seed = self.parameterAsInt(parameters, self.SEED, context)
        out = self.parameterAsString(parameters, self.OUTPUT, context)
        if r_gray < r_pos:
            raise QgsProcessingException("La zona grigia deve essere più ampia della distanza dei positivi.")
        if cells.crs().isGeographic():
            raise QgsProcessingException("Il layer delle celle deve essere in un CRS metrico (es. UTM).")
        for name in ("id", "score"):
            if cells.fields().indexOf(name) < 0:
                raise QgsProcessingException("Manca il campo '%s' nel layer delle celle." % name)

        tr = QgsCoordinateTransform(sites.sourceCrs(), cells.crs(), context.transformContext())
        pts, idx = {}, QgsSpatialIndex()
        for f in sites.getFeatures():
            g = QgsGeometry(f.geometry())
            if g.isEmpty():
                continue
            g.transform(tr)
            g = g.centroid()
            f2 = f.__class__(f)
            f2.setGeometry(g)
            pts[f.id()] = g
            idx.addFeature(f2)
        if not pts:
            raise QgsProcessingException("Nessun sito noto valido.")

        rows, groups = [], {k: [] for k in FOLDERS}
        for c in cells.getFeatures():
            g = c.geometry()
            near = idx.intersects(g.boundingBox().buffered(r_gray))
            d = min((g.distance(pts[i]) for i in near), default=float("inf"))
            s = float(c["score"])
            if d <= r_pos:
                k = "Positivi_ANE"
            elif d <= r_gray:
                k = "Zona_grigia"
            elif s >= pos_thr:
                k = "Da_verificare"
            elif s < neg_thr:
                k = "Negativi"
            else:
                k = None
            tpath = tile_file(c, tiles)
            rows.append([os.path.basename(tpath), round(s, 4), None if d == float("inf") else round(d, 1), k])
            if k:
                groups[k].append(tpath)

        neg = groups["Negativi"]
        if ratio > 0:
            n = int(round(len(groups["Positivi_ANE"]) * ratio))
            random.Random(seed).shuffle(neg)
            groups["Negativi"] = sorted(neg[:n])
            kept = {os.path.basename(x) for x in groups["Negativi"]}
            for r in rows:
                if r[3] == "Negativi" and r[0] not in kept:
                    r[3] = "Negativi_non_campionati"

        missing = 0
        for k in FOLDERS:
            os.makedirs(os.path.join(out, k), exist_ok=True)
            for src in groups[k]:
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(out, k, os.path.basename(src)))
                else:
                    missing += 1
        with open(os.path.join(out, "smistamento_%s.csv" % __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["tile", "score", "distanza_sito_m", "cartella"])
            w.writerows(rows)
        for k in FOLDERS:
            feedback.pushInfo("%s: %d tile" % (k, len(groups[k])))
        if missing:
            feedback.pushWarning("Tile non trovate nella cartella: %d" % missing)
        return {self.OUTPUT: out}
