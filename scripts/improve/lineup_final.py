"""The lineup model for the live shadow: the setting B1 chose, trained on every candidate row of 2021-25 (line-ups only: no match result, nothing from 2026).
First repeats B1's last fold (second half of 2025) and must give its chances again.

    python scripts/improve/lineup_final.py [--write]     -> data/paper/lineup_model.txt
"""
import glob, pickle, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/improve")]
from lolbot import lineup_guess as LG
from lineup_fit import SET

b = ROOT / "data/search/moves"
J, _ = pickle.loads((b / "jobs.pkl").read_bytes())
d = pd.concat([pd.read_parquet(f) for f in glob.glob(str(b / "cand_*.parquet"))], ignore_index=True)
t = J["T"].to_numpy()[d["job"]]
fit = lambda m, s: lgb.train({"objective": "binary", "verbose": -1, "num_threads": 2, "seed": 1, "deterministic": True, **{k: v for k, v in s.items() if k != "n"}}, lgb.Dataset(d.loc[m, LG.USED], d.loc[m, "y"]), s["n"])
a = pd.Timestamp("2025-07-01", tz="UTC").value
old = pd.read_parquet(b / "chances.parquet")
assert (old["player"] == d["player"]).all() and (old["job"] == d["job"]).all()
gap = {}
for n, s in SET.items():
    p = fit(t < a - 3 * LG.DAY, s).predict(d.loc[t >= a, LG.USED]); gap[n] = float(np.abs(p - old.loc[t >= a, "p"]).max())
print("largest difference from B1's chances, second half of 2025:", gap)
use = min(gap, key=gap.get); assert gap[use] < 1e-9
m = fit(np.ones(len(d), bool), SET[use]); print("setting", use, "| rows", len(d), "| to", pd.Timestamp(t.max()))
if "--write" in sys.argv:
    LG.MODEL.write_text(m.model_to_string(), encoding="utf-8"); print("written", LG.MODEL)
