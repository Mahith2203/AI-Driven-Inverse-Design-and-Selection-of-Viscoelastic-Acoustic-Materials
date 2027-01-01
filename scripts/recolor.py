"""Recolour a rendered PNG from an old saturated palette to the current soft palette.

Only for figures whose source data is no longer available (e.g. data-curation figures and the v2 training curves).
Each pixel is modelled as an anti-aliased blend t*c_old + (1-t)*white; matching pixels become t*c_new + (1-t)*white.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acoustinv.plotting import PALETTE  # noqa: E402

OLD = {  # old colour -> index into PALETTE (or explicit hex)
    "#2563eb": 0, "#dc2626": 1, "#059669": 2, "#d97706": 3, "#7c3aed": 4, "#0891b2": 5, "#be185d": 6,
    "#1f77b4": 0, "#d62728": 1, "#2ca02c": 2, "#ff7f0e": 3, "#9467bd": 4, "#17becf": 5, "#e377c2": 6,
}


def _rgb(h):
    h = h.lstrip("#"); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255


def recolor_png(path, out=None, tol=0.06):
    im = Image.open(path).convert("RGBA"); a = np.asarray(im).astype(float) / 255
    rgb = a[..., :3].reshape(-1, 3); new = rgb.copy(); best = np.full(len(rgb), np.inf)
    d = 1 - rgb                                             # deviation from white
    for h, j in OLD.items():
        c = _rgb(h); v = 1 - c
        t = np.clip(d @ v / (v @ v), 0, 1)
        res = np.linalg.norm(d - t[:, None] * v, axis=1)
        m = (res < tol) & (t > 0.08) & (res < best)
        cn = _rgb(PALETTE[j] if isinstance(j, int) else j)
        new[m] = 1 - t[m, None] * (1 - cn); best[m] = res[m]
    a[..., :3] = new.reshape(a.shape[:2] + (3,))
    Image.fromarray((a * 255).round().astype(np.uint8)).save(out or path)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        recolor_png(p); print("recoloured", p)
