import math
import os

import numpy as np
from qgis.core import (
    QgsCategorizedSymbolRenderer, QgsEditorWidgetSetup, QgsFeature,
    QgsFeatureSink, QgsField, QgsFields, QgsFillSymbol, QgsGeometry,
    QgsMapRendererSequentialJob, QgsMapSettings, QgsProcessing,
    QgsProcessingAlgorithm, QgsProcessingException,
    QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFile, QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMapLayer, QgsProcessingParameterBoolean, QgsProcessingParameterRasterLayer, QgsProject, QgsRasterLayer, QgsProcessingParameterNumber,
    QgsProcessingUtils, QgsRectangle, QgsRendererCategory, QgsWkbTypes,
)
from qgis.PyQt.QtCore import QEventLoop, QSize
from qgis.PyQt.QtGui import QColor, QImage

from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform

from .compat import (FAST_INSERT, NO_THREADING, NUM_DOUBLE, NUM_INT, T_DOUBLE,
                     T_INT, T_STRING, VECTOR_POLYGON, WKB_POLYGON)
from .core import EnkiModel, classify, default_model_path
from .deps import ensure_onnxruntime, has_onnxruntime

try:
    FMT_RGB888 = QImage.Format.Format_RGB888
except AttributeError:
    FMT_RGB888 = QImage.Format_RGB888


def default_image_layer():
    """A satellite layer of the project, if there is one."""
    for lyr in QgsProject.instance().mapLayers().values():
        src = lyr.source().lower()
        if isinstance(lyr, QgsRasterLayer) and ("lyrs%3ds" in src or "lyrs=s" in src
                                                 or "satellite" in lyr.name().lower()):
            return lyr.id()
    return None


def utm_crs_for(geom, crs, ctx):
    """UTM zone (WGS 84) containing the centre of the area."""
    c = QgsGeometry(geom.centroid())
    c.transform(QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem("EPSG:4326"), ctx))
    lon, lat = c.asPoint().x(), c.asPoint().y()
    zone = int((lon + 180) // 6) + 1
    return QgsCoordinateReferenceSystem("EPSG:%d" % ((32600 if lat >= 0 else 32700) + zone))


def render_cell(layer, crs, ctx, rect, px):
    ms = QgsMapSettings()
    ms.setLayers([layer])
    ms.setDestinationCrs(crs)
    ms.setTransformContext(ctx)
    ms.setExtent(rect)
    ms.setOutputSize(QSize(px, px))
    ms.setBackgroundColor(QColor(255, 255, 255))
    job = QgsMapRendererSequentialJob(ms)
    loop = QEventLoop()
    job.finished.connect(loop.quit)
    job.start()
    loop.exec()
    img = job.renderedImage().convertToFormat(FMT_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    ptr = img.constBits()
    ptr.setsize(h * bpl)
    arr = np.frombuffer(ptr, np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    return arr.copy()


def save_png(rgb_float, path):
    a = np.ascontiguousarray(np.clip(np.rint(rgb_float), 0, 255).astype(np.uint8))
    h, w = a.shape[:2]
    QImage(a.tobytes(), w, h, 3 * w, FMT_RGB888).copy().save(path)


class EnkiDetect(QgsProcessingAlgorithm):
    AREA, LAYER, MODEL, CELL, OVERLAP, PX, MAXAREA, TILES, SITES, OUTPUT = (
        "AREA", "LAYER", "MODEL", "CELL", "OVERLAP", "PX", "MAXAREA", "TILES", "SITES", "OUTPUT")

    def name(self):
        return "detect"

    def displayName(self):
        return "Enki - riconosci tell in un'area"

    def shortHelpString(self):
        return (
            "Divide l'area in celle da 350 m, ne esporta l'immagine dal layer scelto "
            "e calcola il punteggio Enki (probabilità di tell, in %). "
            "Positivo: >= 99%; da verificare: 98-99%. "
            "Il campo 'etichetta' (Sì/No/Dubbio) serve a raccogliere le verifiche "
            "per riaddestrare il modello. Se l'area è in gradi o in Web Mercator viene riproiettata "
            "nella zona UTM. Il modello è stato addestrato su immagini satellitari ad alta "
            "risoluzione (circa 0,1 m/px): con altre fonti i punteggi possono cambiare."
        )

    def flags(self):
        return super().flags() | NO_THREADING

    def createInstance(self):
        return EnkiDetect()

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.AREA, "Area da analizzare (poligono)", [VECTOR_POLYGON]))
        self.addParameter(QgsProcessingParameterRasterLayer(
            self.LAYER, "Layer immagine (satellite o ortofoto)",
            defaultValue=default_image_layer()))
        self.addParameter(QgsProcessingParameterFile(
            self.MODEL, "Modello ONNX", extension="onnx",
            defaultValue=default_model_path()))
        self.addParameter(QgsProcessingParameterNumber(
            self.CELL, "Lato della cella (m)", NUM_DOUBLE, 350.0, minValue=10))
        self.addParameter(QgsProcessingParameterBoolean(
            self.OVERLAP, "Griglia sovrapposta: aggiunge una seconda griglia spostata di mezza cella "
            "(tempo doppio; evita di tagliare i siti tra due celle)", False))
        self.addParameter(QgsProcessingParameterNumber(
            self.PX, "Pixel per cella in esportazione", NUM_INT, 3023, minValue=350))
        self.addParameter(QgsProcessingParameterNumber(
            self.MAXAREA, "Area massima (km²)", NUM_DOUBLE, 10.0, minValue=0.1))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.TILES, "Cartella dove salvare le tile (per le etichette)", optional=True))
        self.addParameter(QgsProcessingParameterFeatureSource(
            self.SITES, "Siti noti per lo smistamento automatico (facoltativo, es. ANE)", optional=True))
        self.addParameter(QgsProcessingParameterFeatureSink(
            self.OUTPUT, "Celle Enki", VECTOR_POLYGON))

    def processAlgorithm(self, parameters, context, feedback):
        src = self.parameterAsSource(parameters, self.AREA, context)
        crs = src.sourceCrs()
        geom = QgsGeometry.unaryUnion([f.geometry() for f in src.getFeatures()])
        if crs.isGeographic() or crs.authid() == "EPSG:3857":
            utm = utm_crs_for(geom, crs, context.transformContext())
            geom.transform(QgsCoordinateTransform(crs, utm, context.transformContext()))
            feedback.pushInfo("Area riproiettata in %s." % utm.authid())
            crs = utm
        if geom.isEmpty():
            raise QgsProcessingException("L'area è vuota.")
        area_km2 = geom.area() / 1e6
        max_km2 = self.parameterAsDouble(parameters, self.MAXAREA, context)
        if area_km2 > max_km2:
            raise QgsProcessingException(
                "Area di %.2f km², oltre il limite di %.2f km²." % (area_km2, max_km2))

        if not has_onnxruntime():
            ensure_onnxruntime()
            raise QgsProcessingException(
                "Manca il pacchetto onnxruntime: dopo l'installazione riavvia QGIS e rilancia Enki.")
        layer = self.parameterAsRasterLayer(parameters, self.LAYER, context)
        if not isinstance(layer, QgsRasterLayer):
            raise QgsProcessingException("Scegli un layer raster (satellite o ortofoto).")
        model = EnkiModel(self.parameterAsFile(parameters, self.MODEL, context))
        cell = self.parameterAsDouble(parameters, self.CELL, context)
        overlap = self.parameterAsBool(parameters, self.OVERLAP, context)
        px = self.parameterAsInt(parameters, self.PX, context)
        tiles = self.parameterAsString(parameters, self.TILES, context)
        self.sites = parameters.get(self.SITES) or None
        if self.sites and not tiles:
            tiles = os.path.join(QgsProcessingUtils.tempFolder(), "enki_tiles")
            feedback.pushInfo("Tile salvate in " + tiles)
        self.tiles = tiles
        import datetime
        run_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if tiles:
            os.makedirs(tiles, exist_ok=True)

        fields = QgsFields()
        fields.append(QgsField("id", T_INT))
        fields.append(QgsField("score", T_DOUBLE))
        fields.append(QgsField("classe", T_STRING))
        fields.append(QgsField("etichetta", T_STRING))
        fields.append(QgsField("griglia", T_STRING))
        fields.append(QgsField("tile", T_STRING))
        sink, self.dest_id = self.parameterAsSink(
            parameters, self.OUTPUT, context, fields, WKB_POLYGON, crs)

        bb = geom.boundingBox()
        cells = []
        offsets = [("A", 0.0)] + ([("B", cell / 2.0)] if overlap else [])
        for gname, off in offsets:
            y = bb.yMinimum() - off
            while y < bb.yMaximum():
                x = bb.xMinimum() - off
                while x < bb.xMaximum():
                    r = QgsRectangle(x, y, x + cell, y + cell)
                    g = QgsGeometry.fromRect(r)
                    if g.intersection(geom).area() > 0.01 * cell * cell:
                        cells.append((r, g, gname))
                    x += cell
                y += cell
        feedback.pushInfo("Area %.2f km², %d celle." % (area_km2, len(cells)))

        n_pos = 0
        for i, (r, g, gname) in enumerate(cells, start=1):
            if feedback.isCanceled():
                break
            rgb = render_cell(layer, crs, context.transformContext(), r, px)
            s = model.score(rgb)
            tile_name = "%s_%d.png" % (run_tag, i) if tiles else None
            if tiles:
                from .core import tf_bilinear
                save_png(tf_bilinear(rgb), os.path.join(tiles, tile_name))
            c = classify(s)
            n_pos += c == "positivo"
            f = QgsFeature(fields)
            f.setGeometry(g)
            f.setAttributes([i, round(s, 4), c, None, gname, tile_name])
            sink.addFeature(f, FAST_INSERT)
            feedback.setProgress(100.0 * i / len(cells))
        feedback.pushInfo("Celle positive (>= 99%%): %d su %d." % (n_pos, len(cells)))
        return {self.OUTPUT: self.dest_id}

    def postProcessAlgorithm(self, context, feedback):
        lyr = QgsProcessingUtils.mapLayerFromString(self.dest_id, context)
        if lyr is None:
            return {self.OUTPUT: self.dest_id}
        idx = lyr.fields().indexOf("etichetta")
        lyr.setEditorWidgetSetup(idx, QgsEditorWidgetSetup(
            "ValueMap", {"map": [{"Sì": "Sì"}, {"No": "No"}, {"Dubbio": "Dubbio"}]}))
        cats = []
        for value, fill, outline in (
                ("positivo", "160,60,30,170", "110,40,20"),
                ("da verificare", "215,160,70,150", "150,105,40"),
                ("negativo", "0,0,0,0", "150,135,115")):
            sym = QgsFillSymbol.createSimple(
                {"color": fill, "outline_color": outline, "outline_width": "0.2"})
            cats.append(QgsRendererCategory(value, sym, value))
        lyr.setRenderer(QgsCategorizedSymbolRenderer("classe", cats))
        lyr.triggerRepaint()
        if getattr(self, "sites", None) and self.tiles:
            import processing
            out = os.path.join(self.tiles, "smistamento")
            processing.run("enki:sort_known_sites", {
                "CELLS": lyr, "TILES": self.tiles, "SITES": self.sites, "OUTPUT": out},
                context=context, feedback=feedback)
            feedback.pushInfo("Tile smistate in " + out)
        return {self.OUTPUT: self.dest_id}
