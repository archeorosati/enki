from qgis.core import (
    QgsApplication, QgsFeature, QgsGeometry, QgsProcessingProvider, QgsProject,
    QgsRasterLayer, QgsVectorLayer,
)
from qgis.gui import QgsMapToolExtent
from qgis.PyQt.QtWidgets import QAction

from .alg_detect import EnkiDetect
from .alg_export import EnkiExport


class EnkiProvider(QgsProcessingProvider):
    def id(self):
        return "enki"

    def name(self):
        return "Enki"

    def loadAlgorithms(self):
        self.addAlgorithm(EnkiDetect())
        self.addAlgorithm(EnkiExport())


class EnkiPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.action = None
        self.tool = None
        self.prev_tool = None

    def initProcessing(self):
        self.provider = EnkiProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def initGui(self):
        self.initProcessing()
        self.action = QAction(
            QgsApplication.getThemeIcon("/mActionSelectRectangle.svg"),
            "Enki: disegna l'area da analizzare", self.iface.mainWindow())
        self.action.setCheckable(True)
        self.action.triggered.connect(self.start_drawing)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("Enki", self.action)

    def unload(self):
        if self.action:
            self.iface.removeToolBarIcon(self.action)
            self.iface.removePluginMenu("Enki", self.action)
        if self.tool and self.iface.mapCanvas().mapTool() is self.tool:
            self.iface.mapCanvas().unsetMapTool(self.tool)
        if self.provider:
            QgsApplication.processingRegistry().removeProvider(self.provider)

    def start_drawing(self, checked=True):
        canvas = self.iface.mapCanvas()
        if not checked:
            if self.tool:
                canvas.unsetMapTool(self.tool)
            return
        self.prev_tool = canvas.mapTool()
        self.tool = QgsMapToolExtent(canvas)
        self.tool.setAction(self.action)
        self.tool.extentChanged.connect(self.area_drawn)
        canvas.setMapTool(self.tool)
        self.iface.messageBar().pushInfo(
            "Enki", "Trascina un rettangolo sulla mappa per scegliere l'area.")

    def area_drawn(self, rect):
        canvas = self.iface.mapCanvas()
        if rect.isEmpty():
            return
        crs = canvas.mapSettings().destinationCrs()
        lyr = QgsVectorLayer("Polygon?crs=" + crs.authid(), "Area Enki", "memory")
        f = QgsFeature()
        f.setGeometry(QgsGeometry.fromRect(rect))
        lyr.dataProvider().addFeatures([f])
        QgsProject.instance().addMapLayer(lyr)
        self.tool.clearRubberBand()
        canvas.unsetMapTool(self.tool)
        if self.prev_tool:
            canvas.setMapTool(self.prev_tool)
        self.action.setChecked(False)
        import processing
        params = {"AREA": lyr.id()}
        raster = self.iface.activeLayer()
        if isinstance(raster, QgsRasterLayer):
            params["LAYER"] = raster.id()
        processing.execAlgorithmDialog("enki:detect", params)
