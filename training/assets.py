"""Download the game files once before starting several processes
(otherwise they overwrite each other on the first run, e.g. on Kaggle)."""

import subprocess
import sys

_DONE = False
_CODE = "import pystk2; pystk2.init(pystk2.GraphicsConfig.none()); pystk2.clean()"


def ensure_assets():
    global _DONE
    if not _DONE:
        subprocess.run([sys.executable, "-c", _CODE], check=True)
        _DONE = True
