"""How often would the input alarm have fired on past matches? Inputs only: no prices, no results.

Baseline from 2022-2025, tested on the first games of 2026 (first games of a series), for both models; then the rolling check on
each block of 200 matches in a row.

    python scripts/alarm_rates.py
"""
import numpy as np, pandas as pd
from lolbot import bmodel, input_check as C
from lolbot.live import LIVE_EXTRAS, PROC

b = bmodel.training_features()
t = pd.read_parquet(PROC / "game_features.parquet")
for nm in LIVE_EXTRAS:
    ex = pd.read_parquet(PROC / f"extra_features_{nm}.parquet")
    t = t.drop(columns=[c for c in ex.columns if c != "gameid" and c in t.columns]).merge(ex, on="gameid", how="left")
T = lambda s: pd.Timestamp(s, tz="UTC")
for name, d in (("bavg", b), ("trpr", t)):
    d = d[(d["game"] == 1) & (d["date"] >= T("2022-01-01")) & (d["date"] < T("2026-12-21")) & ~d["gameid"].str.startswith("lp:")].sort_values("date").reset_index(drop=True)
    X, new = C.inputs(d, name), (d["date"] >= T("2026-01-01")).to_numpy()
    base = C.summary(X[~new])
    Y, D = X[new].reset_index(drop=True), d[new]
    rare = [c for c in Y.columns if base[c]["missing"] < C.RARE]
    gone = Y[rare].isna().any(axis=1)
    far = pd.DataFrame({c: (Y[c] < (C.ROOM if c in C.GROWS else 1) * base[c]["lo"] - 1e-9) | (Y[c] > (C.ROOM if c in C.GROWS else 1) * base[c]["hi"] + 1e-9) for c in Y.columns})
    form = Y[[c for c in Y.columns if base[c]["missing"] >= C.RARE]].isna().any(axis=1)
    print(f"[{name}] {len(Y)} matches of 2026: a normally present input missing {gone.mean():.2%}, out of range {far.any(axis=1).mean():.2%}, either {(gone | far.any(axis=1)).mean():.2%}; form missing {form.mean():.2%}")
    print("   out of range most often:", far.sum().sort_values(ascending=False).head(5).to_dict())
    hits = [C.rolling_rows(Y.iloc[i:i + 200], base) for i in range(0, len(Y) - 199, 200)]
    print(f"   rolling check: {sum(bool(h) for h in hits)} of {len(hits)} blocks of 200 warn")
    s = pd.Series([x.split(":")[0] for h in hits for x in h]).value_counts()
    print("  ", s.head(8).to_dict(), "| dates of the blocks that warn:", [f"{D['date'].iloc[i * 200]:%b %d}" for i, h in enumerate(hits) if h][:12])
    # power: a fault planted in one input of each block, over every input that normally varies
    res = {"half missing": 0, "stuck at 0": 0, "times 3": 0}
    cols = [c for c in Y.columns if base[c]["varies"] and c not in ("playoffs", "game_num", "international")]
    B0 = Y.iloc[1000:1200]
    for c in cols:
        for k, v in (("half missing", B0[c].where(np.arange(200) % 2 == 0)), ("stuck at 0", 0.0), ("times 3", 3 * B0[c])):
            res[k] += any(h.startswith(c + ":") for h in C.rolling_rows(B0[[c]].assign(**{c: v}), base))
    print(f"   planted faults found, of {len(cols)} inputs:", res)
