"""H33 aging curve at the season reset.
1. Birthdates (Leaguepedia Players) joined to OE players by normalized name (unique matches only).
2. Off-season change per player: z-scored gold diff at 15 (within position and year) in the
   first 10 games of year Y+1 minus the last 10 of year Y, same league both times, regressed on
   age at Jan 1 of Y+1 (piecewise linear, knots 20, 23, 26). Walk-forward by year: the curve
   applied at the Y+1 reset uses only transitions ending in Y or earlier.
3. Feature: per player, curve(age) x fade (1 - games so far this year / 15, floor 0); summed per
   side, blue - red -> extra_features_aging[_last|_roster].parquet. Research only."""
import numpy as np, pandas as pd
from lolbot.lineups import POS, last_lineups, roster_adjusted
from lolbot.matching import norm

PROC = "data/processed"
pg = pd.read_parquet(f"{PROC}/player_games.parquet", columns=["player_key", "playername", "date", "year", "league", "position", "golddiffat15"])
bd = pd.read_parquet("data/leaguepedia/player_birthdates.parquet")
bd["n"] = bd.ID.fillna("").map(lambda s: norm(s).replace(" ", ""))
uniq = bd.groupby("n").filter(lambda x: len(x) == 1).set_index("n").Birthdate
names = pg.dropna(subset=["playername"]).groupby("player_key").playername.agg(lambda s: s.value_counts().index[0])
pk_bd = names.map(lambda s: uniq.get(norm(s).replace(" ", ""))).dropna()
print(f"OE players {names.size:,}; with a unique birthdate match {pk_bd.size:,} ({pk_bd.size / names.size:.0%})")
pg = pg.dropna(subset=["golddiffat15"])
pg["z"] = pg.groupby(["position", "year"]).golddiffat15.transform(lambda s: (s - s.mean()) / s.std())
pg = pg.sort_values("date")
rows = []
for (pk, y), x in pg.groupby(["player_key", "year"]):
    rows.append((pk, y, x.z.head(10).mean(), x.z.tail(10).mean(), x.league.iloc[0], x.league.iloc[-1], len(x)))
py = pd.DataFrame(rows, columns=["pk", "year", "first10", "last10", "lg_first", "lg_last", "n"]).set_index(["pk", "year"])
tr = []
for (pk, y), r in py.iterrows():
    if (pk, y + 1) in py.index and pk in pk_bd.index:
        nx = py.loc[(pk, y + 1)]
        if r.n >= 10 and nx.n >= 10 and r.lg_last == nx.lg_first:
            age = (pd.Timestamp(year=int(y) + 1, month=1, day=1) - pk_bd[pk].tz_localize(None) if pk_bd[pk].tzinfo else
                   pd.Timestamp(year=int(y) + 1, month=1, day=1) - pk_bd[pk]).days / 365.25
            if 15 <= age <= 35:
                tr.append({"pk": pk, "to_year": int(y) + 1, "age": age, "change": nx.first10 - r.last10})
tr = pd.DataFrame(tr)
print(f"off-season transitions with age: {len(tr):,} ({tr.to_year.min()}-{tr.to_year.max()})")
basis = lambda a: np.column_stack([np.ones_like(a), a, np.maximum(a - 20, 0), np.maximum(a - 23, 0), np.maximum(a - 26, 0)])
curves = {}
for Y in range(2021, 2028):
    h = tr[tr.to_year < Y]
    if len(h) >= 300:
        X = basis(h.age.to_numpy()); beta = np.linalg.lstsq(X.T @ X + 1.0 * np.eye(5), X.T @ h.change.to_numpy(), rcond=None)[0]
        beta[0] -= h.change.mean()  # centred: an unmatched player (0) counts as an average one
        curves[Y] = beta
ages = np.array([17, 19, 21, 23, 25, 27, 29])
for Y in (2024, 2025, 2026):
    if Y in curves:
        c = basis(ages.astype(float)) @ curves[Y]
        print(f"curve applied at the {Y} reset (fit on transitions before {Y}): " + ", ".join(f"{a}: {v:+.3f}" for a, v in zip(ages, c)))
all_c = tr.assign(b=pd.cut(tr.age, [15, 19, 21, 23, 25, 27, 35])).groupby("b", observed=True).change.agg(["size", "mean"])
print("raw mean change (z of gd15) by age at the reset, all years:"); print(all_c.round(3).to_string())

games = pd.read_parquet(f"{PROC}/games.parquet")
gcount = pg.groupby(["player_key", "year"]).cumcount()  # games before this one in the year
pg["k"] = gcount
kmap = pg.set_index(["player_key", pg.date])["k"]


def adj(long):
    """long: gameid, side, date, player_key -> diff per game."""
    long = long.copy()
    long["year"] = long.date.dt.year
    bdx = long.player_key.map(pk_bd)
    age = (pd.to_datetime(long.year.astype(str) + "-01-01") - pd.to_datetime(bdx).dt.tz_localize(None)).dt.days / 365.25
    # games played earlier this year by that player (before this date)
    first = pg.groupby(["player_key", "year"]).date.apply(list).to_dict()
    n_before = [sum(1 for d in first.get((p, y), []) if d < t) for p, y, t in zip(long.player_key, long.year, long.date)]
    fade = np.maximum(0, 1 - np.array(n_before) / 15)
    val = np.zeros(len(long))
    for Y, beta in curves.items():
        m = (long.year == Y).to_numpy() & age.notna().to_numpy()
        if m.any():
            val[m] = basis(age.to_numpy()[m]) @ beta
    long["v"] = val * fade
    s = long.pivot_table(index="gameid", columns="side", values="v", aggfunc="sum").fillna(0)
    return pd.DataFrame({"gameid": s.index, "diff_aging": (s.get("Blue", 0) - s.get("Red", 0)).to_numpy()})


lg = []
for side, s in (("Blue", "blue"), ("Red", "red")):
    x = games[["gameid", "date"] + [f"{s}_{p}" for p in POS]].melt(id_vars=["gameid", "date"], value_name="player_key").drop(columns="variable")
    lg.append(x.assign(side=side))
actual = adj(pd.concat(lg).dropna(subset=["player_key"]))
actual = games[["gameid"]].merge(actual, on="gameid", how="left").fillna({"diff_aging": 0.0})
actual.to_parquet(f"{PROC}/extra_features_aging.parquet", index=False)
print(f"actual-lineup feature: nonzero {(actual.diff_aging != 0).mean():.1%}, sd {actual.diff_aging.std():.4f}")
first = games.sort_values(["date", "game"]).drop_duplicates("series_id")
is_first = games["gameid"].isin(set(first["gameid"]))
last = last_lineups(games, is_first)
for kind in ("last", "roster"):
    tl = last if kind == "last" else roster_adjusted(last, pd.read_parquet("data/leaguepedia/roster_changes.parquet"),
                                                      pd.read_parquet(f"{PROC}/player_games.parquet"), 6.0)
    alt = adj(tl[["gameid", "side", "date", "player_key"]].dropna(subset=["player_key"]))
    full = actual.set_index("gameid")
    full.loc[alt.gameid.to_numpy(), "diff_aging"] = alt.diff_aging.to_numpy()
    full.reset_index().to_parquet(f"{PROC}/extra_features_aging_{kind}.parquet", index=False)
    print(f"{kind} lineups: written")
