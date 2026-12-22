"""Leak test for H27: live-code predictions for every Jul-Oct 2026 series, each made from
data before midnight UTC of the day BEFORE the series' day (the live path sees only games
before `asof`). Writes data/processed/live_replay_preds.parquet."""
import sys, io, contextlib
import pandas as pd
import lolbot.live as L

PROC = L.PROC
games = pd.read_parquet(PROC / "games.parquet")
tg = pd.read_parquet(PROC / "team_games.parquet")
pg = pd.read_parquet(PROC / "player_games.parquet")
gf = pd.read_parquet(PROC / "game_features.parquet")
series = pd.read_parquet(PROC / "series.parquet")
first = games.sort_values(["date", "game"]).drop_duplicates("series_id").set_index("series_id")
platt, shape = L.calibrators()
out = []
for day in pd.date_range(sys.argv[1] if len(sys.argv) > 1 else "2026-07-01", sys.argv[2] if len(sys.argv) > 2 else "2026-10-31", freq="D", tz="UTC"):
    asof = day - pd.Timedelta(days=1)
    s = series[(series["start"] >= day) & (series["start"] < day + pd.Timedelta(days=1)) & series["best_of"].isin([1, 3, 5])]
    if s.empty:
        continue
    mu = pd.DataFrame({"team_a": s["team_a"].to_numpy(), "team_b": s["team_b"].to_numpy(),
                       "start": first.loc[s["series_id"], "date"].to_numpy(), "best_of": s["best_of"].to_numpy(),
                       "league": s["league"].to_numpy()})
    with contextlib.redirect_stdout(io.StringIO()):
        feats = L.features_for(mu, asof, games, tg, pg)
        pr = L.predict(feats, L.final_model(asof, gf), platt, shape)
    pr["series_id"] = s["series_id"].to_numpy()[: len(pr)] if len(pr) == len(s) else None
    if len(pr) != len(s):
        print(f"{day:%Y-%m-%d}: {len(pr)} predictions for {len(s)} series; skipped", flush=True)
        continue
    out.append(pr[["series_id", "team_a", "team_b", "p_series_a"]])
    print(f"{day:%Y-%m-%d}: {len(pr)} series", flush=True)
pd.concat(out).to_parquet(PROC / "live_replay_preds.parquet", index=False)
print("done")
