"""Step 3 — Generate the synthetic training set with exact physics (LHS over the physically valid design space)."""
import time

from _common import setup

from acoustinv.config import save_json
from acoustinv.dataset import generate_dataset

cfg = setup(__doc__)
t0 = time.time()
stats = generate_dataset(cfg, cfg.path("processed"))
stats["seconds"] = time.time() - t0
save_json(stats, cfg.path("results") / "dataset_stats.json")
for k, v in stats.items():
    print(k, v)
