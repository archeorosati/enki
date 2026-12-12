"""Enum names that changed between QGIS 3 (Qt5) and QGIS 4 (Qt6)."""
from qgis.core import (
    Qgis, QgsFeatureSink, QgsProcessing, QgsProcessingAlgorithm,
    QgsProcessingParameterFile, QgsProcessingParameterNumber, QgsWkbTypes,
)


def _pick(old_owner, old_name, new_path):
    if hasattr(old_owner, old_name):
        return getattr(old_owner, old_name)
    obj = Qgis
    for part in new_path.split("."):
        obj = getattr(obj, part)
    return obj


VECTOR_POLYGON = _pick(QgsProcessing, "TypeVectorPolygon", "ProcessingSourceType.VectorPolygon")
NUM_DOUBLE = _pick(QgsProcessingParameterNumber, "Double", "ProcessingNumberParameterType.Double")
NUM_INT = _pick(QgsProcessingParameterNumber, "Integer", "ProcessingNumberParameterType.Integer")
NO_THREADING = _pick(QgsProcessingAlgorithm, "FlagNoThreading", "ProcessingAlgorithmFlag.NoThreading")
FILE_FOLDER = _pick(QgsProcessingParameterFile, "Folder", "ProcessingFileParameterBehavior.Folder")
WKB_POLYGON = _pick(QgsWkbTypes, "Polygon", "WkbType.Polygon")
FAST_INSERT = getattr(QgsFeatureSink, "FastInsert", None) or QgsFeatureSink.Flag.FastInsert

try:
    from qgis.PyQt.QtCore import QVariant
    T_INT, T_DOUBLE, T_STRING = QVariant.Int, QVariant.Double, QVariant.String
except (ImportError, AttributeError):
    from qgis.PyQt.QtCore import QMetaType
    T_INT, T_DOUBLE, T_STRING = QMetaType.Type.Int, QMetaType.Type.Double, QMetaType.Type.QString
