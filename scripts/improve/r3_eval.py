"""R3: does it cost accuracy when a match OE lacks is filled in from Leaguepedia?   python scripts/improve/r3_eval.py [2024-25]
Without an argument only 2022-23 is shown (code check); 2024-25 is read once."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

b = H.setup("base")
a, f = pd.read_parquet(b / "pred_now.parquet"), pd.read_parquet(b.parent / "fill" / "pred_now.parquet")
g = pd.read_parquet(b.parent / "fill" / "proc" / "games.parquet", columns=["gameid", "date", "blue_key", "red_key"])
x = g[g["gameid"].str.startswith("lp:")]
by = pd.concat([x[["blue_key", "date"]].set_axis(["k", "d"], axis=1), x[["red_key", "date"]].set_axis(["k", "d"], axis=1)]).groupby("k")["d"].apply(list).to_dict()
day = pd.Timedelta(days=1)
a["hit"] = [any(day < t - d <= 10 * day for k in (p, q) for d in by.get(k, [])) for p, q, t in zip(a["team_a"], a["team_b"], a["t"])]
teams = {k for k in by}
for w in sys.argv[1:] or ["2022-23"]:
    d = H.within(a, w)
    print(f"== {w}: {len(x[(x['date'] >= pd.Timestamp(H.WINDOW[w][0], tz='UTC')) & (x['date'] < pd.Timestamp(H.WINDOW[w][1], tz='UTC'))])} filled games")
    H.show("affected, minor", H.compare(d, f, set(d.loc[d["hit"] & d["minor"], "gameid"])))
    H.show("not affected, minor", H.compare(d, f, set(d.loc[~d["hit"] & d["minor"], "gameid"])))
    H.show("all major", H.compare(d, f, set(d.loc[~d["minor"], "gameid"])))
    same = d["minor"] & ~d["hit"] & (d["team_a"].isin(teams) | d["team_b"].isin(teams))
    ff = f.set_index("gameid")["loss"]
    print(f"   with stand-ins: affected {ff.reindex(d.loc[d['hit'] & d['minor'], 'gameid']).mean():.4f}, other matches of the same teams {ff.reindex(d.loc[same, 'gameid']).mean():.4f} (n {int(same.sum())})")
