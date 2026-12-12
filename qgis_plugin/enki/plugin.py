from qgis.core import QgsApplication, QgsProcessingProvider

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

    def initProcessing(self):
        self.provider = EnkiProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def initGui(self):
        self.initProcessing()

    def unload(self):
        if self.provider:
            QgsApplication.processingRegistry().removeProvider(self.provider)
