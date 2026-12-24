"""Part C: test of lolbot.player_props against simple averages. No prices.

  python scripts/improve/props_test.py prep <box>                 matches, truths and baseline inputs   -> <box>/props.pkl
  python scripts/improve/props_test.py tune <box> <i> <n>         settings i, i+n, ... on 2022-23       -> <box>/props_tune_<i>.csv
  python scripts/improve/props_test.py run <box> <window> [seed]  the scores of one window              -> <box>/props_<window>.pkl
"""
import itertools
import json
import pickle
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

POS = ["top", "jng", "mid", "bot", "sup"]
HALF = [pd.Timestamp(x, tz="UTC").value for x in ("2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2027-01-01")]


def prep(box):
    b = H.setup(box)
    import asof as A
    from lolbot import player_props as P
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    src = b / "proc" if box != "b26" else b.parent / "proc26"
    if box == "b26":  # only the map chances of 2026; nothing here compares them with results
        import engine as E
        s = E.data()["s"].set_index("row").loc[J["row"]]
        pr = pd.DataFrame(dict(gameid=A.tables()["g"]["gameid"].to_numpy()[J["row"]], pg=pd.read_parquet(b / "pg.parquet")["pg"], **{c: s[c].to_numpy() for c in ("minor", "day", "best_of", "league")}))
    else:
        pr = pd.read_parquet(b / "pred_now.parquet")
    pg = pd.read_parquet(src / "player_games.parquet", columns=["gameid", "date", "league", "side", "position", "player_key", "team_key", "result", "kills", "deaths", "assists"])
    gm = pd.read_parquet(src / "games.parquet", columns=["gameid", "gamelength", "blue_key", "red_key", "series_id", "game"])
    d = P.rows(pg, gm)
    nm = P.norms(d[d["t"] < HALF[0]])
    g = A.tables()["g"]
    ids = g["gameid"].to_numpy()[J["row"]]
    J = J.assign(gameid=ids).merge(pr[["gameid", "pg", "minor", "day", "best_of", "league"]], on="gameid", how="left")
    # truth per map: [side of game 1's blue team, role]; later maps are aligned by team
    cube = {k: d[k].to_numpy().reshape(-1, 2, 5) for k in ("k", "d", "a", "player", "win", "team")}
    at = {x: i for i, x in enumerate(d["game"].to_numpy()[::10])}
    sid = gm.set_index("gameid")["series_id"]
    games = gm[gm["gameid"].isin(at)].assign(at=lambda x: x["gameid"].map(at)).sort_values("at").groupby("series_id")["at"].apply(list).to_dict()
    ok = np.array([x in at for x in ids]) & J["pg"].notna().to_numpy()
    n = len(J)
    y = {k: np.full((n, 5, 2, 5), -1.) for k in "kda"}
    act, win = np.full((n, 5, 2, 5), None, object), np.full((n, 5), -1)
    for i in np.flatnonzero(ok):
        z = games[sid[ids[i]]]
        z = z[z.index(at[ids[i]]):][:5]
        tm = cube["team"][z[0], 0, 0]
        for j, q in enumerate(z):
            o = [0, 1] if cube["team"][q, 0, 0] == tm else [1, 0]
            for k in "kda":
                y[k][i, j] = cube[k][q][o]
            act[i, j], win[i, j] = cube["player"][q][o], cube["win"][q, o[0], 0]
    lu = np.array([[[p if isinstance(p, str) else None for p in x] for x in z] for z in rec["lineup"]], object)
    started = np.where(np.equal(lu, act[:, 0]), True, False)
    m = pd.DataFrame(dict(u=J["U"].to_numpy() - H.HOUR, league=g["league"].astype(str).to_numpy()[J["row"]], blue=g["blue_key"].to_numpy()[J["row"]], red=g["red_key"].to_numpy()[J["row"]], p=J["pg"], best_of=J["best_of"].fillna(1).astype(int)))
    m["lineups"] = list(lu)
    # last ten games of each player, and what the opponent gave up to the position in its last ten
    by, opp = {k: i for k, i in d.groupby("player").indices.items()}, {k: i for k, i in d.groupby(["opp", "role"]).indices.items()}
    e, v = d["e"].to_numpy(), d[["k", "d", "a"]].to_numpy()
    s10, med, c10, o10 = np.full((n, 2, 5, 3), np.nan), np.full((n, 2, 5, 3), np.nan), np.zeros((n, 2, 5)), np.full((n, 2, 5, 3), np.nan)
    for i in np.flatnonzero(ok):
        for s in (0, 1):
            for r in range(5):
                x = by.get(lu[i, s, r])
                if x is not None:
                    x = x[e[x] <= m["u"].iat[i]][-10:]
                    c10[i, s, r] = len(x)
                    if len(x):
                        s10[i, s, r], med[i, s, r] = v[x].mean(0), np.median(v[x], 0)
                x = opp.get((m["red" if s == 0 else "blue"].iat[i], r))
                if x is not None:
                    x = x[e[x] <= m["u"].iat[i]][-10:]
                    if len(x):
                        o10[i, s, r] = v[x].mean(0)
    keep = ok & (win[:, 0] >= 0)
    take = lambda x: x[keep]
    out = dict(d=d, nm=nm, m=m[keep].reset_index(drop=True), J=J.loc[keep, ["gameid", "T", "minor", "day", "best_of"]].reset_index(drop=True), y={k: take(v) for k, v in y.items()}, win=take(win), started=take(started),
               s10=take(s10), med=take(med), c10=take(c10), o10=take(o10))
    if box == "b26":  # the models are fitted on 2021-25 as well
        old = pickle.load(open(b.parent / "base" / "props.pkl", "rb"))
        assert all(np.allclose(old["nm"][k], nm[k], atol=2e-3) for k in "kda"), "the normals differ"
        cat = lambda x, y: pd.concat([x, y], ignore_index=True) if isinstance(x, pd.DataFrame) else np.concatenate([x, y])
        out = {**{k: ({j: cat(old[k][j], out[k][j]) for j in out[k]} if k == "y" else cat(old[k], out[k])) for k in out if k not in ("d", "nm")}, "d": d, "nm": old["nm"]}
        (b / "props_setup.json").write_text((b.parent / "base" / "props_setup.json").read_text())
    pickle.dump(out, open(b / "props.pkl", "wb"))
    print("matches", keep.sum(), "assumed starters who started", round(started[keep].mean(), 4))


def truth(z, i, maps=1):
    return dict(win=z["win"][i, 0], **{k: z["y"][k][i, 0] for k in "kda"})


def models(z, q, t, shape=True):
    """Fitted on everything before each half-year: {start of the half-year: Model}."""
    from lolbot import player_props as P
    from lolbot.series_shape import _observed_index, fit as sfit
    out = {}
    sub = lambda i: {k: v[i] for k, v in q.items()}
    for a in HALF[:-1]:
        i = np.flatnonzero(t < a - 3 * 86400 * 10**9)
        sh = {}
        if shape:
            w = z["win"][i]
            n = (w >= 0).sum(1)
            for bo in (3, 5):
                j = z["m"]["best_of"].to_numpy()[i] == bo
                if j.sum() > 150:
                    sh[bo] = sfit(q["p"][i][j], _observed_index((w[j] == 1).sum(1), (w[j] == 0).sum(1), bo), bo)
        out[a] = P.Model.fit(sub(i), truth(z, i), sh, z["nm"]["exe"])
    return out


def nb_ll(k, mu, r):
    from scipy.special import gammaln
    return gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu))


GRID = dict(hl_player=(12, 25, 50), hl_team=(8, 15, 30), m_player=(30, 60, 120), m_team=(30, 60, 120), m_opp=(60, 120, 300), other=(1., .7, .4), opp_pos=(0., .5, 1.), hl_league=(20, 40, 80))


def tune(box, i, n):
    """One setting at a time around the start values (22 rows + start); the score is the count's log loss with a spread fitted per stat and position."""
    from scipy.optimize import minimize_scalar
    from lolbot import player_props as P
    b = H.setup(box)
    z = pickle.load(open(b / "props.pkl", "rb"))
    base = P.Setup(**json.loads((b / "props_setup.json").read_text())) if (b / "props_setup.json").exists() else P.Setup()
    S = [base] + [replace(base, **{k: v}) for k, vs in GRID.items() for v in vs if v != getattr(base, k)]
    t = z["J"]["T"].to_numpy()
    use = np.flatnonzero(t < HALF[4])
    z["m"], z["y"], z["win"], z["started"] = z["m"].iloc[use], {k: v[use] for k, v in z["y"].items()}, z["win"][use], z["started"][use]
    t = t[use]
    d = z["d"][z["d"]["t"] < HALF[4]]
    out = []
    for s in S[i::n]:
        q = P.features(P.History(d, z["nm"], s), z["m"])
        mm = models(z, q, t, shape=False)
        tot = []
        for a, e in zip(HALF[:4], HALF[1:5]):
            j = (t >= a) & (t < e)
            mu = P.means(mm[a], {k: v[j] for k, v in q.items()})
            tot.append([mu[x] for x in P.STATS])
        w = t >= HALF[0]
        row = asdict(s)
        for c, k in enumerate("kda"):
            m, y, ok = np.concatenate([x[c] for x in tot]), z["y"][k][w, 0], z["started"][w]
            ll = [minimize_scalar(lambda lr: -nb_ll(y[:, :, r][ok[:, :, r]], m[:, :, r][ok[:, :, r]], np.exp(lr)).mean(), bounds=(0, 7), method="bounded").fun for r in range(5)]
            row[k] = float(np.mean(ll))
        row["all"] = row["k"] + row["d"] + row["a"]
        out.append(row)
        print({k: round(v, 5) for k, v in row.items()}, flush=True)
        pd.DataFrame(out).to_csv(b / f"props_tune_{i}.csv", index=False)


if __name__ == "__main__":
    H.setup(sys.argv[2])
    import run as R
    R.low_priority()
    if sys.argv[1] == "prep":
        prep(sys.argv[2])
    elif sys.argv[1] == "tune":
        tune(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        from props_run import run
        run(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
