"""Install onnxruntime into the Python used by QGIS, after asking the user.

QGIS 3 ships numpy 1.x: compiled parts of QGIS (GDAL bindings, other plugins)
can break if pip upgrades it to numpy 2, so numpy is pinned below 2 there.
QGIS 4 ships numpy 2 and gets the latest versions.
"""
import importlib
import os
import shutil
import subprocess
import sys


def has_onnxruntime():
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _numpy_major():
    try:
        import numpy
        return int(numpy.__version__.split(".")[0])
    except Exception:
        return None


def find_python():
    """Return the Python executable that belongs to this QGIS, or None."""
    exe = sys.executable or ""
    d = os.path.dirname(exe)
    cands = []
    if "python" in os.path.basename(exe).lower():
        cands.append(exe)
    cands += [
        os.path.join(d, "bin", "python3"),      # macOS: QGIS.app/Contents/MacOS/bin
        os.path.join(d, "python3"),
        os.path.join(d, "python.exe"),          # Windows OSGeo4W/bin
        os.path.join(d, "python3.exe"),
        os.path.join(sys.prefix, "python.exe"),  # Windows apps/Python3x
        os.path.join(sys.prefix, "bin", "python3"),
        shutil.which("python3") or "",
    ]
    for c in cands:
        if c and os.path.isfile(c):
            try:
                out = subprocess.run(
                    [c, "-c", "import sys; print(sys.prefix)"],
                    capture_output=True, text=True, timeout=30)
                if os.path.realpath(out.stdout.strip()) == os.path.realpath(sys.prefix):
                    return c
            except Exception:
                continue
    return None


def install_onnxruntime(log=print):
    """Install onnxruntime; return True on success. QGIS must be restarted after."""
    pkgs = ["onnxruntime"]
    if (_numpy_major() or 2) < 2:
        pkgs.append("numpy<2")
    py = find_python()
    if py:
        for extra in ([], ["--user"]):
            cmd = [py, "-m", "pip", "install"] + extra + pkgs
            log("Eseguo: " + " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            log(r.stdout[-2000:] + r.stderr[-2000:])
            if r.returncode == 0:
                importlib.invalidate_caches()
                return True
        return False
    # fallback: pip in-process
    try:
        from pip._internal.cli.main import main as pipmain
    except ImportError:
        log("pip non disponibile nel Python di QGIS.")
        return False
    ok = pipmain(["install"] + pkgs) == 0
    importlib.invalidate_caches()
    return ok


def ensure_onnxruntime(parent=None):
    """Ask, install, and tell the user to restart. Return True if ready now."""
    if has_onnxruntime():
        return True
    from qgis.PyQt.QtWidgets import QMessageBox
    try:
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
    except AttributeError:
        yes, no = QMessageBox.Yes, QMessageBox.No
    ans = QMessageBox.question(
        parent, "Enki",
        "Enki ha bisogno del pacchetto Python 'onnxruntime', che non è installato.\n\n"
        "Lo installo ora nel Python di QGIS? Serve la connessione a internet.",
        yes | no)
    if ans != yes:
        return False
    msgs = []
    ok = install_onnxruntime(msgs.append)
    if ok:
        QMessageBox.information(
            parent, "Enki", "Installazione completata. Riavvia QGIS e rilancia Enki.")
    else:
        QMessageBox.warning(
            parent, "Enki",
            "Installazione non riuscita. Vedi il README del plugin per l'installazione "
            "manuale.\n\n" + "\n".join(msgs)[-1500:])
    return False
