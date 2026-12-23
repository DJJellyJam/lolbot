"""Part L (review item C1): live-code predictions rebuilt at every real update time (12:30 and 00:30
UTC = 07:30 and 19:30 Central in summer), each from only the games FINISHED by then (start + length + 5 min).

For every series starting within 48 h of an update time: one prediction. A bet at time t then uses the
latest prediction made at or before t. Work on a copy of data/processed so a data update can't
change the inputs mid-run. Parts are independent and can run side by side:

    python scripts/research/asof_preds.py --proc <copy> --out <dir> --part 0 --parts 6
    python scripts/research/asof_preds.py --proc <copy> --check     # same numbers as the plain live code?
"""
import argparse, contextlib, io, pickle, time
from pathlib import Path
import pandas as pd
import lolbot.live as L, lolbot.extra_features as X, lolbot.ratings as R

ap = argparse.ArgumentParser(); ap.add_argument("--proc", required=True); ap.add_argument("--out", default="data/processed/asof")
ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1); ap.add_argument("--check", action="store_true")
ap.add_argument("--from", dest="w0", default="2026-06-29T00:30"); ap.add_argument("--to", dest="w1", default="2026-10-31T23:59")
a = ap.parse_args()
P = Path(a.proc); L.PROC = X.PROC = P
games, tg, gf, series = [pd.read_parquet(P / f"{n}.parquet") for n in ("games", "team_games", "game_features", "series")]
SC = ["gameid", "date", "player_key", "team_key", "result", "kills", "deaths", "assists", "teamkills", "golddiffat15",
      "xpdiffat15", "csdiffat15", "damageshare", "earnedgoldshare", "vspm", "dpm", "cspm"]
pg = pd.read_parquet(P / "player_games.parquet", columns=None if a.check else SC + ["playername", "teamname"])
L.PARAMS["num_threads"] = 2
end = games.set_index("gameid").date + pd.to_timedelta(games.set_index("gameid").gamelength.fillna(2400), unit="s") + pd.Timedelta(minutes=5)
states = L.player_states(pg)
# player_states keeps no gameid; the finished-game cut is made on (player, date) below.
pend = pg[["player_key", "date", "gameid"]].drop_duplicates(["player_key", "date"]); pend["end"] = pend.gameid.map(end)
states = states.merge(pend[["player_key", "date", "end"]], on=["player_key", "date"], how="left")
platt, shape = L.calibrators()
tf0, pf0 = L.team_form, X.patch_features


def fast_form(t):  # form is computed team by team, so other teams' rows change nothing
    k = set(t.loc[t.gameid.astype(str).str.startswith("live:"), "team_key"])
    return tf0(t[t.team_key.isin(k)])


def fast_patch(g):  # same: per-team running values
    s = g[g.gameid.astype(str).str.startswith("live:")]
    k = set(s.blue_key) | set(s.red_key)
    return pf0(g[g.blue_key.isin(k) | g.red_key.isin(k)])


CUT = pd.Timestamp(a.w0, tz="UTC") - pd.Timedelta(days=2)  # every game before this is finished at every update time
rh0, Pool0, made = L.run_hybrid, R._Pool, []


def _keep(*k):
    made.append(Pool0(*k)); return made[-1]


R._Pool = _keep; rh0(games[games.date < CUT], L._best_hybrid()); R._Pool = Pool0
STATE = pickle.dumps(made)  # player and team ratings after all games before CUT


def fast_hybrid(g, prm):  # the same loop, started from the saved ratings
    ready = iter(pickle.loads(STATE)); R._Pool = lambda *k: next(ready)
    try:
        return rh0(g[g.date >= CUT], prm)
    finally:
        R._Pool = Pool0


def slim(p):  # roster_adjusted reads only the last game per player and team, and the teams' names
    q = p[["player_key", "playername", "team_key", "teamname", "date", "gameid"]]
    n = q.dropna(subset=["playername"]).sort_values("date").drop_duplicates(["player_key", "team_key"], keep="last")
    return pd.concat([q.drop_duplicates(["team_key", "teamname"]), n]).drop_duplicates()


OLD, NEW = slim(pg[pg.date < CUT]), pg[pg.date >= CUT][["player_key", "playername", "team_key", "teamname", "date", "gameid"]]
if not a.check:
    del pg


def run(asof, fast=True):
    s = series[(series.start > asof) & (series.start <= asof + pd.Timedelta(hours=60)) & series.best_of.isin([1, 3, 5])]
    if s.empty:
        return None
    done = set(end.index[end <= asof])
    mu = s[["team_a", "team_b", "start", "best_of", "league"]].reset_index(drop=True)
    L.team_form, X.patch_features, L.run_hybrid = (fast_form, fast_patch, fast_hybrid) if fast else (tf0, pf0, rh0)
    p = slim(pd.concat([OLD, NEW[NEW.gameid.isin(done)]])) if fast else pg[pg.gameid.isin(done)]
    with contextlib.redirect_stdout(io.StringIO()):
        f = L.features_for(mu, asof, games[games.gameid.isin(done)], tg[tg.gameid.isin(done)], p,
                           states=states[states.end <= asof].drop(columns="end") if fast else None)
        r = L.predict(f, L.final_model(asof, gf[gf.gameid.isin(done)]), platt, shape)
    assert len(r) == len(s)
    return pd.DataFrame({"asof": asof, "series_id": s.series_id.to_numpy(), "team_a": r.team_a.to_numpy(), "p_series_a": r.p_series_a.to_numpy()})


if a.check:
    for t in (pd.Timestamp("2026-07-19 12:30", tz="UTC"), pd.Timestamp("2026-10-03 00:30", tz="UTC")):
        t0 = time.time(); x = run(t); t1 = time.time(); y = run(t, fast=False)
        print(f"check at {t}: {len(x)} series, largest difference {(x.p_series_a - y.p_series_a).abs().max():.2e}; {t1 - t0:.1f}s vs {time.time() - t1:.1f}s")
else:
    grid = pd.date_range(pd.Timestamp(a.w0, tz="UTC"), pd.Timestamp(a.w1, tz="UTC"), freq="12h")[a.part::a.parts]
    out = [r for r in (run(t) for t in grid) if r is not None]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_parquet(Path(a.out) / f"part{a.part}.parquet", index=False)
    print(f"part {a.part}: {len(grid)} update times, {sum(map(len, out))} predictions")
