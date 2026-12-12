"""Enki core: preprocessing and ONNX inference, with no TensorFlow dependency.

The resize reproduces tf.image.resize(method="bilinear", antialias=False),
which was used to compute the published test scores. A different resize
(for example PIL bilinear) changes the scores noticeably.
"""
import os

import numpy as np

INPUT_SIZE = 350          # model input, pixels
POSITIVE = 99.0           # score >= 99%  -> positive detection (as in the article)
TO_CHECK = 98.0           # 98% <= score < 99% -> to be checked


def tf_bilinear(a, size=INPUT_SIZE):
    """Resize an HxWxC array like tf.image.resize(bilinear, antialias=False)."""
    h, w = a.shape[:2]

    def idx(n_in, n_out):
        x = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
        x = np.clip(x, 0, None)
        x0 = np.minimum(np.floor(x).astype(int), n_in - 1)
        x1 = np.minimum(x0 + 1, n_in - 1)
        return x0, x1, (x - x0).astype(np.float32)

    y0, y1, wy = idx(h, size)
    x0, x1, wx = idx(w, size)
    a = a.astype(np.float32)
    top = a[y0][:, x0] * (1 - wx)[None, :, None] + a[y0][:, x1] * wx[None, :, None]
    bot = a[y1][:, x0] * (1 - wx)[None, :, None] + a[y1][:, x1] * wx[None, :, None]
    return top * (1 - wy)[:, None, None] + bot * wy[:, None, None]


def default_model_path():
    return os.path.join(os.path.dirname(__file__), "model", "enki0_0.onnx")


class EnkiModel:
    def __init__(self, path):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError(
                "The Python package 'onnxruntime' is missing in QGIS. "
                "See the plugin README for how to install it."
            ) from e
        if not os.path.isfile(path):
            raise FileNotFoundError("Model file not found: " + path)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def score(self, rgb):
        """rgb: HxWx3 array with values 0-255. Returns the tell score in percent."""
        x = tf_bilinear(rgb)[None].astype(np.float32)
        out = self.session.run(None, {self.input_name: x})[0][0]
        return float(out[1]) * 100.0


def classify(score):
    if score >= POSITIVE:
        return "positivo"
    if score >= TO_CHECK:
        return "da verificare"
    return "negativo"
