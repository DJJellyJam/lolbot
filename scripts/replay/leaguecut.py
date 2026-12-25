"""Decision 4 (2026-12-24): stand-in games from 2 days before OE's newest game of EACH LEAGUE (at most 14 days back) instead of one date for all.
How much do predictions move, for matches with a team in an added game and for all others? Predictions only.

    python scripts/replay/leaguecut.py 0801_1230 [--behind LCKC,EM]     --behind: OE has none of these leagues' games of the last 10 days
"""
import contextlib, io, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import states as S, week as K
import numpy as np, pandas as pd
from lolbot import data

name = sys.argv[1]; behind = sys.argv[3].split(",") if "--behind" in sys.argv else []
plan = pd.read_parquet(S.R / "plan.parquet").rename(columns={"name": "name_"}); row = next(r for r in plan.itertuples(index=False) if r.name_ == name); assert row.kind == "full"
t0, box, home = time.time(), S.R / f"lc_{name}_{len(behind)}", S.R
P = {}
if behind:
    rp = pd.read_pickle
    pd.read_pickle = lambda f: (lambda d: d[~(d["league"].isin(behind) & (pd.to_datetime(d["date"], utc=True, errors="coerce") > row.start - pd.Timedelta(days=10)))])(rp(f))
for k in ((None, 14) if behind else (14,)):
    data.LEAGUE_CUT_DAYS = k; S.R = box / str(k); (S.R).mkdir(parents=True, exist_ok=True)
    shutil.copytree(home / "static", S.R / "static", dirs_exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        S.build(row, box / f"b{k}")
    shutil.rmtree(S.R / "static"); P[k] = S.R / "states"
if not behind:
    P[None] = home / "states"
W, V = K.World(), K.Venues(); K.L._get = V.get
got = {}
real = K.L.model_probs
def grab(model, mk, mu, now, games, tg, pg):
    r = real(model, mk, mu, now, games, tg, pg); got["i"] = r[1]; return r
K.L.model_probs = grab
R = {}
for k, d in P.items():
    K.R = home; W.set(row.ready + pd.Timedelta(minutes=1)); W.mem.clear()
    K.L.PROC = K.extra_features.PROC = K.bmodel.PROC = d / name
    with contextlib.redirect_stdout(io.StringIO()):
        pk = K.L.picks(.5, 48, 100., log=False)
    R[k] = ({(x["team_a"], x["team_b"]): (x["league"], x["p_series_a"]) for x in got["i"]}, set(pk[pk["pick"]].apply(lambda r: (r["venue"], r["market"], r["team"]), axis=1)) if len(pk) else set(), pd.read_parquet(d / name / "games.parquet"))
a, b = R[None], R[14]
add = b[2][~b[2]["gameid"].isin(a[2]["gameid"])]; tm = set(add["blue_key"]) | set(add["red_key"])
x = pd.DataFrame([dict(k=k, league=v[0], d=abs(v[1] - b[0][k][1]), hit=k[0] in tm or k[1] in tm) for k, v in a[0].items() if k in b[0] and v[1] is not None and b[0][k][1] is not None])
print(f"{name} behind {behind or 'nothing'}: added {len(add)} games {add.groupby('league').size().to_dict()}, removed {int((~a[2]['gameid'].isin(b[2]['gameid'])).sum())}")
for h, d in x.groupby("hit"):
    print(f"  {'a team in an added game' if h else 'unrelated':24s} {len(d):3d} matches: median {d['d'].median():.4f}, 95% {d['d'].quantile(.95):.4f}, largest {d['d'].max():.4f}")
u = x[~x["hit"]].nlargest(4, "d"); print("  largest unrelated:", [(r.league, round(r.d, 4), r.league in set(add["league"])) for r in u.itertuples()], f"| picks {len(a[1])} -> {len(b[1])}, {len(a[1] ^ b[1])} differ | {time.time() - t0:.0f}s")
shutil.rmtree(box, ignore_errors=True)
