"""The line-up shadow's live code (lineup_guess.Guesser + live.features_for + bmodel) against the research code of B1 ("best"), on seven busy updates of a month of 2025.
Same check as the main model's (logs/gates/parity_joined.py): series chances must agree. No result is used.

    python scripts/improve/lineup_parity.py 2025-09-01
"""
import contextlib, io, pickle, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/improve")]
import harness as H
b = H.setup("moves")
import lightgbm as lgb, numpy as np, pandas as pd
import asof as A
import lolbot.live as L, lolbot.extra_features as X, lolbot.bmodel as B
from lolbot import lineup_guess as LG, input_check as IC
from lolbot.evaluate import series_prob
from lolbot.lineups import player_states
from lineup_fit import SET, lineups as research_guess

M = pd.Timestamp(sys.argv[1], tz="UTC"); HR = pd.Timedelta(hours=1); t0 = time.time()
P = A.PROC; L.PROC = X.PROC = P
rcp, rd = pd.read_parquet, lambda f: pd.read_parquet(P / f"{f}.parquet")
games, tg, pg, series = (rd(f) for f in ("games", "team_games", "player_games", "series"))
J, rec = pickle.loads((b / "jobs.pkl").read_bytes()); ref = rcp(b / "pred_b1_best.parquet"); now_ = rcp(b / "pred_b1_now.parquet")
g_ = A.tables()["g"]; assert (ref["gameid"].to_numpy() == g_["gameid"].to_numpy()[J["row"]]).all()
J = J.assign(gameid=ref["gameid"].to_numpy(), blue=g_["blue_key"].to_numpy()[J["row"]], red=g_["red_key"].to_numpy()[J["row"]], sid=ref["series_id"].to_numpy(), bo=ref["best_of"].to_numpy(), league=ref["league"].to_numpy(), pg=ref["pg"].to_numpy(), pg_now=now_["pg"].to_numpy())
ch = rcp(b / "chances.parquet"); best = research_guess(J, rec, ch)
W = (J["T"] >= M.value) & (J["T"] < (M + pd.offsets.MonthBegin(1)).as_unit("ns").value)
pick = J[W].groupby("U").size().sort_values(ascending=False).index[:14:2]
# the line-up model of B1's fold (trained on matches before the half-year)
cut = pd.Timestamp(f"{M.year}-{'07' if M.month > 6 else '01'}-01", tz="UTC").value
import glob
d = pd.concat([rcp(f) for f in glob.glob(str(b / "cand_*.parquet"))], ignore_index=True); m = J["T"].to_numpy()[d["job"]] < cut - 3 * LG.DAY; s = SET["large"]
bst = lgb.train({"objective": "binary", "verbose": -1, "num_threads": 2, "seed": 1, "deterministic": True, **{k: v for k, v in s.items() if k != "n"}}, lgb.Dataset(d.loc[m, LG.USED], d.loc[m, "y"]), s["n"])
tmp = Path(sys.argv[2] if len(sys.argv) > 2 else b) / f"parity_model_{sys.argv[1]}.txt"; tmp.write_text(bst.model_to_string(), encoding="utf-8"); LG.MODEL = tmp
ap, names = pickle.loads((b / "appear.pkl").read_bytes())
world = LG.World(ap, names, pg, rcp(P / "roster_changes.parquet"))
end = games.set_index("gameid")["date"] + pd.to_timedelta(games.set_index("gameid")["gamelength"].fillna(2400), unit="s")
train = B.build(games, tg, pg, None, X.patch_features(games)); train = train[train["gameid"].map(end) <= M - pd.Timedelta(hours=72)]
S = player_states(pg, B.HL_PLAYER); q = pg[["player_key", "date", "gameid"]].drop_duplicates(["player_key", "date"]); q["end"] = q["gameid"].map(end)
S = S.merge(q[["player_key", "date", "end"]], on=["player_key", "date"], how="left")
rp = lambda f, *a, **k: rcp(P / "roster_changes.parquet", *a, **k) if str(f).endswith("roster_changes.parquet") else rcp(f, *a, **k)
out, kept, lu = [], {}, [0, 0, 0]
for U in pick:
    asof = pd.Timestamp(U, tz="UTC").as_unit("us"); x = J[J["U"] == U]; done = set(end.index[end <= asof - HR])
    mu = pd.DataFrame(dict(team_a=x["blue"].to_numpy(), team_b=x["red"].to_numpy(), start=pd.to_datetime(x["T"].to_numpy(), utc=True).astype(games["date"].dtype), best_of=x["bo"].to_numpy(), league=x["league"].to_numpy(), playoffs=g_["playoffs"].fillna(0).astype(bool).to_numpy()[x["row"]]))
    g, t, p = (z[z["gameid"].isin(done)] for z in (games, tg, pg)); st = S[S["end"] <= asof - HR].drop(columns="end")
    gu = LG.Guesser(g, p, asof, mu, dict(games=len(g), to=g["date"].max(), world=world), post=LG.HOUR); gu.op = LG.openings(g_["league"].to_numpy(), A.tables()["start"])
    pd.read_parquet = rp
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if not kept:
                B.predict(L.features_for(mu, asof, g, t, p, states=st, model="bavg"), train, {1: 1., 3: 1., 5: 1.}, threads=2, kept=kept)
            f = L.features_for(mu, asof, g, t, p, states=st, model="bavg", guess=gu)
            r = B.predict_kept(f, IC.inputs(f, "bavg"), kept)
            f0 = L.features_for(mu, asof, g, t, p, states=st, model="bavg"); r0 = B.predict_kept(f0, IC.inputs(f0, "bavg"), kept)  # the primary's rule, for comparison
    finally:
        pd.read_parquet = rcp
    for i, j in enumerate(x.index):
        for si, c in enumerate(("lineup_a", "lineup_b")):
            a, z = [y if isinstance(y, str) else None for y in f[c].iloc[i]], [y if isinstance(y, str) else None for y in best[j][si]]
            lu[0] += 1; lu[1] += a == z; lu[2] += z != [y if isinstance(y, str) else None for y in rec["lineup"][j][si]]
    out.append(pd.DataFrame(dict(sid=x["sid"].to_numpy(), bo=x["bo"].to_numpy(), live=r["p_game_a"].to_numpy(), live_now=r0["p_game_a"].to_numpy(), patch=f["diff_patch_resid"].to_numpy(), ref=x["pg"].to_numpy(), now=x["pg_now"].to_numpy(), U=U, j=x.index.to_numpy(), league=x["league"].to_numpy(), known_a=[(tg.loc[tg["gameid"].isin(done), "team_key"] == k).sum() for k in x["blue"]], known_b=[(tg.loc[tg["gameid"].isin(done), "team_key"] == k).sum() for k in x["red"]], lu_a=f["lineup_a"].map(str).to_numpy(), lu_b=f["lineup_b"].map(str).to_numpy(), ov_a=f["blue_p_overlap_prev"].to_numpy(), ov_b=f["red_p_overlap_prev"].to_numpy(), r_ov=[str(rec["ov"][i]) for i in x.index])))
o = pd.concat(out, ignore_index=True); d = pd.Series(np.abs(series_prob(o["live"], o["bo"]) - series_prob(o["ref"], o["bo"]))).dropna(); e = pd.Series(np.abs(series_prob(o["now"], o["bo"]) - series_prob(o["ref"], o["bo"]))).dropna()
print(f"{sys.argv[1]}: {len(o)} matches; line-ups the same as research {lu[1]} of {lu[0]} ({lu[2]} differ from the primary's rule); series chance: largest difference {d.max():.2e}, median {d.median():.2e}, over 0.001: {(d > 1e-3).sum()} | guess against primary's rule: median {e.median():.4f}, largest {e.max():.3f} | {time.time() - t0:.0f}s")
dn = np.abs(series_prob(o["live_now"], o["bo"]) - series_prob(o["now"], o["bo"])); print(f"  the primary's own rule on the same matches: largest {np.nanmax(dn):.2e}, over 0.001: {(dn > 1e-3).sum()}")
z = o.assign(d=d, d_now=dn)[d > 1e-3]
for r in z.itertuples():
    print("  over:", {k: v for k, v in r._asdict().items() if k != "Index"})
