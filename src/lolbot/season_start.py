"""Season openers: how good is the model in the first 4 weeks of each league's season, and
can the offseason rating reset / new-player penalties be tuned for them?

  report   log loss on openers vs the rest of the season, by year and model; Kalshi market
           vs model on the 2026 openers
  tune     hybrid rating grid scored on 2024-25 openers with the HONEST lineup (each team's
           previous lineup, optionally roster-adjusted), reported on 2026 openers

    python -m lolbot.season_start report
    python -m lolbot.season_start tune [--lineups last|roster]
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from lolbot.evaluate import MAJOR_LEAGUES, scores
from lolbot.lineups import POS, _best_hybrid, last_lineups, roster_adjusted
from lolbot.ratings import PROC, ROOT, _expect, run_hybrid

OPENER_DAYS = 28


def opener_flags(s: pd.DataFrame, date_col: str = "start") -> pd.Series:
    """True for series in the first OPENER_DAYS of their league's calendar year, for leagues
    whose year starts in January-February (domestic leagues, not international events)."""
    y = s[date_col].dt.year
    first = s.groupby([s["league"], y])[date_col].transform("min")
    return (s[date_col] < first + pd.Timedelta(days=OPENER_DAYS)) & (first.dt.month <= 2)


def report(models=("gbmN", "trbaselast", "trbaseroster", "trprroster", "hybrid")) -> None:
    print(f"=== Openers = first {OPENER_DAYS} days of each league's year (leagues starting Jan-Feb) ===")
    for m in models:
        f = PROC / f"{m}_series_preds.parquet"
        if not f.exists():
            print(f"{m}: missing")
            continue
        sp = pd.read_parquet(f)
        sp = sp[(sp["start"] >= "2024-01-01") & sp["p_series_a"].notna() & sp["a_win"].notna()]
        sp["opener"] = opener_flags(sp)
        print(f"\n{m}")
        for (yr, op), d in sp.groupby([sp["start"].dt.year, "opener"]):
            s = scores(d["a_win"], d["p_series_a"])
            print(f"  {yr} {'openers' if op else 'rest   '} n={s['n']:5}  logloss {s['logloss']:.4f}  acc {s['acc']:.3f}  ece {s['ece']:.3f}")
    rows = PROC / "backtest_rows_trprroster.parquet"
    if rows.exists():
        r = pd.read_parquet(rows)
        r = r[r["venue"] == "kalshi"].sort_values("x_is_a", ascending=False).drop_duplicates("series_id")
        sp = pd.read_parquet(PROC / "trprroster_series_preds.parquet")[["series_id", "start", "league"]]
        sp["opener"] = opener_flags(sp)
        r = r.merge(sp[["series_id", "opener"]], on="series_id")
        print("\nKalshi 2026, 6h before start (series priced at the lead):")
        for op, d in r.groupby("opener"):
            print(f"  {'openers' if op else 'rest   '} n={len(d):4} market {scores(d['won'], d['p_mkt'])['logloss']:.4f} "
                  f"model {scores(d['won'], d['p_model'])['logloss']:.4f}")


def _alt_lineups(games: pd.DataFrame, mode: str, lead_h: float = 6.0) -> dict:
    first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
    is_first = games["gameid"].isin(set(first["gameid"]))
    tg = last_lineups(games, is_first)
    if mode == "roster":
        pg = pd.read_parquet(PROC / "player_games.parquet")
        rc = pd.read_parquet(ROOT / "data" / "leaguepedia" / "roster_changes.parquet")
        tg = roster_adjusted(tg, rc, pg, lead_h)
    tg = tg[tg["player_key"].notna()]
    alt = {}
    for (gid, side), d in tg.groupby(["gameid", "side"]):
        alt.setdefault(gid, [[], []])[0 if side == "Blue" else 1] = d["player_key"].tolist()
    return {k: tuple(v) for k, v in alt.items()}


def _score(hp: pd.DataFrame, prm, mask) -> dict:
    d = hp[mask & hp["s_blue_alt"].notna() & hp["blue_win"].notna()]
    p = _expect(d["s_blue_alt"] - d["s_red_alt"] + prm.blue_adv)
    return scores(d["blue_win"], p)


def tune(mode: str = "last") -> pd.DataFrame:
    games = pd.read_parquet(PROC / "games.parquet")
    alt = _alt_lineups(games, mode)
    base = _best_hybrid()
    print("base params:", base)
    grid = {"season_regress": [0.2, 0.4, 0.6, 0.8], "new_player_offset": [100.0, 200.0, 300.0],
            "new_team_offset": [0.0, 100.0, 200.0]}
    keys = list(grid)
    s = games[["gameid", "date", "league", "series_id"]].rename(columns={"date": "start"})
    s["opener"] = opener_flags(s)
    op = dict(zip(s["gameid"], s["opener"]))
    out = []
    for vals in itertools.product(*grid.values()):
        prm = replace(base, **dict(zip(keys, vals)))
        t0 = time.time()
        hp = run_hybrid(games, prm, alt_lineups=alt)
        hp["opener"] = hp["gameid"].map(op).fillna(False).astype(bool)
        yr = hp["date"].dt.year
        rec = dict(zip(keys, vals))
        for name, m in (("val_open", hp["opener"] & yr.isin([2024, 2025])),
                        ("val_rest", ~hp["opener"] & yr.isin([2024, 2025])),
                        ("test_open", hp["opener"] & (yr == 2026)),
                        ("test_rest", ~hp["opener"] & (yr == 2026))):
            sc = _score(hp, prm, m)
            rec[f"{name}_ll"], rec[f"{name}_n"] = sc["logloss"], sc["n"]
        out.append(rec)
        print({k: rec[k] for k in keys}, f"val_open {rec['val_open_ll']:.4f} val_rest {rec['val_rest_ll']:.4f} "
              f"test_open {rec['test_open_ll']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(out)
    res.to_csv(PROC / f"season_start_tuning_{mode}.csv", index=False)
    cur = res[(res["season_regress"] == base.season_regress) & (res["new_player_offset"] == base.new_player_offset)
              & (res["new_team_offset"] == base.new_team_offset)]
    best = res.sort_values("val_open_ll").iloc[0]
    print("\ncurrent params:", cur[[c for c in res.columns if c.endswith("_ll")]].round(4).to_dict("records"))
    print("best on 2024-25 openers:", best.round(4).to_dict())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["report", "tune"])
    ap.add_argument("--lineups", default="last", choices=["last", "roster"])
    a = ap.parse_args(argv)
    if a.what == "report":
        report()
    else:
        tune(a.lineups)
    return 0


if __name__ == "__main__":
    sys.exit(main())
