"""Part N: blend weights for the 2027 strategy, fitted as on 2026-12-21 (all of 2026, all leagues, fresh predictions, price 6 h before)."""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "research")]
import engine as E  # noqa: E402
import gates as G  # noqa: E402
from lolbot.backtest import _fit_blend, build_rows, load_model  # noqa: E402

s = E.data()["s"]
b = G.fresh_probs()[1]
sl = G.slopes(b, E.ts("2026-01-01"), E.ts("2024-01-01"))
bo = s["best_of"].to_numpy()
pb = G.sig(np.array([sl[n] for n in bo]) * E.lg_(E.series_prob(b, bo)))
mb = s[["series_id", "start", "league", "best_of", "team_a", "a_win"]].assign(p_series_a=pb).dropna(subset=["p_series_a"]).drop_duplicates("series_id")
mb = mb[mb["start"] >= E.ts("2026-01-01")]
W = {}
for n, m in (("current, as fitted then", load_model("trprroster")), ("B", mb)):
    with contextlib.redirect_stdout(io.StringIO()):
        r = build_rows(m, "2026-01-01", 6, 6, 0.11)
    W[n] = {v: (*(float(x) for x in _fit_blend(g).coef_[0]), int(g["series_id"].nunique())) for v, g in r.groupby("venue")}
    print(n, {v: (round(a, 4), round(c, 4), k) for v, (a, c, k) in W[n].items()})
json.dump(dict(slopes={int(k): float(v) for k, v in sl.items()}, weights=W["B"]), open(G.OUT / "weights_b.json", "w"), indent=1)
