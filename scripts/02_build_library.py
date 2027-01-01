"""Step 2 — Build the real-material selection library from the curated workbook (+ porous fits from step 1)."""
import pandas as pd
from _common import setup

from acoustinv.library import build_library

cfg = setup(__doc__)
pf = cfg.path("processed") / "porous_fits.csv"
porous = pd.read_csv(pf) if pf.exists() else None
inc, exc = build_library(cfg.path("workbook"), cfg.path("library_overrides"), porous)
pe = cfg.path("processed") / "porous_excluded.csv"
if pe.exists():
    exc = pd.concat([exc, pd.read_csv(pe)], ignore_index=True)
inc.to_csv(cfg.path("processed") / "material_library.csv", index=False)
exc.to_csv(cfg.path("processed") / "library_excluded.csv", index=False)
print(f"Included {len(inc)} materials:")
for _, r in inc.iterrows():
    print(f"  {r.material_id:14s} {r.material_class:13s} {r['name'][:55]}")
print(f"Excluded {len(exc)} (see library_excluded.csv):")
for _, r in exc.iterrows():
    print(f"  {r.material_id:14s} {r.reason[:80]}")
