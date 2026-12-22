"""H40 (part J): Polymarket US Bo2 win/draw/loss markets, first-edge entry timing. Descriptive only."""
import contextlib, io, json, sys
from pathlib import Path
from partj_common import *
from partj_common import _last_game_before_series, _logit
from scipy.special import betaln, expit, logit
import lolbot.live as L
from lolbot.matching import norm, sim
from lolbot.polyus import CACHE, _ts, taker_fee

SHARD = sys.argv[1] if len(sys.argv) > 1 else None; MODELS = {}
_, shape = L.calibrators(); a, lk = shape[3]; K = np.exp(lk)


def wdl(p):
    pe = expit(a * logit(np.clip(p, 1e-4, 1 - 1e-4))); al, be = K * pe, K * (1 - pe); B = betaln(al, be)
    return np.array([np.exp(betaln(al + 2, be) - B), 2 * np.exp(betaln(al + 1, be + 1) - B), np.exp(betaln(al, be + 2) - B)]).T


S = pd.read_parquet("data/processed/series.parquet"); gp = pd.read_parquet("data/processed/trprroster_game_preds.parquet").sort_values("game").drop_duplicates("series_id")
sp = gp.merge(S[["series_id", "team_a"]], on="series_id")  # series preds skip Bo2: use game 1's probability
sp["p_game_a"] = np.where(sp.blue_key == sp.team_a, sp.p_blue, 1 - sp.p_blue)
# OE infers best_of from the score, so only 1-1 series are labelled Bo2 and 2-0 ones Bo3. True Bo2
# competitions = league splits with >= 10 draws and no series that reached a third game.
z = S[(S.start >= "2024") & (S.start < "2026") & S.n_games.between(2, 5)].copy(); z["split"] = z['split'].fillna("-")
z["k"] = z.league + "|" + z.year.astype(str) + "|" + z['split'].astype(str) + "|" + z.playoffs.astype(str)
gk = z.groupby("k").agg(dr=("best_of", lambda x: (x == 2).sum()), mx=("n_games", "max")); z = z[z.k.isin(gk[(gk.dr >= 10) & (gk.mx == 2)].index)]
print("true Bo2 league splits:", z.groupby("k").size().to_dict())
v = z.merge(sp[["series_id", "p_game_a"]], on="series_id").dropna(subset=["p_game_a"])
if len(v):
    q = wdl(v.p_game_a.to_numpy()); y = np.where(v.wins_a == 2, 0, np.where(v.wins_a == 1, 1, 2))
    print(f"OE Bo2 2024-25: {len(v)} series, draws actual {np.mean(y == 1):.3f}, shape {q[:, 1].mean():.3f}, independent {np.mean(2 * v.p_game_a * (1 - v.p_game_a)):.3f}; "
          f"3-way log loss {-np.log(q[np.arange(len(y)), y]).mean():.3f} (base rates {-np.log(np.bincount(y, minlength=3)[y] / len(y)).mean():.3f})")
else:
    print("no Bo2 predictions for 2024-25")
ev = [e for e in json.loads((CACHE / "events.json").read_text(encoding="utf-8")) if any("DRAWABLE" in str(m.get("sportsMarketTypeV2")) for m in e.get("markets") or [])]
s2 = S[(S.start >= "2026-07-01") & (S.start < "2026-08-08") & (S.league == "HLL")]
games, tg, pg = (pd.read_parquet(f"data/processed/{f}.parquet") for f in ("games", "team_games", "player_games"))
gf = pd.read_parquet("data/processed/game_features.parquet")
R = build_rows(live_preds(), "2026-01-01", 6, 6, 0.11); R = R[R.venue == "polyus"].copy(); R["month"] = R.start.dt.strftime("%Y-%m")
coef = month_coefs(R); print("series-winner blend used:", {k: x.round(2).tolist() for k, x in coef.items() if k in ("2026-07", "2026-08")})
last = _last_game_before_series(); out, stat = [], []
for e in ev:
    t0 = pd.Timestamp(e["startTime"]); n1, n2 = [norm(x) for x in e["title"].split(" vs. ")]
    c = [(max(min(sim(n1, norm(r.team_a_name)), sim(n2, norm(r.team_b_name))), min(sim(n2, norm(r.team_a_name)), sim(n1, norm(r.team_b_name)))), r)
         for r in s2[(s2.start - t0).abs() < pd.Timedelta(hours=12)].itertuples()]
    c = max(c, key=lambda z: z[0], default=(0, None))
    books, rule = {}, {}
    for m in e["markets"]:
        k = m["slug"].rsplit("-", 1)[1]; h = []
        for w in (-48, -24):
            h += json.loads((CACHE / "history_bo2" / f"{m['slug']}_{w}.json").read_text(encoding="utf-8")).get("history", [])
        q = pd.DataFrame(h) if h else pd.DataFrame(columns=["timestamp", "longPrice", "shortPrice"])
        q = q.assign(ts=pd.to_datetime(q.timestamp, unit="s", utc=True) + pd.Timedelta(seconds=60), ya=q.longPrice.astype(float), na=q.shortPrice.astype(float))
        bad = ~((q.ya > 0) & (q.ya < 1) & (q.na > 0) & (q.na < 1) & (q.ya + q.na - 1 <= 0.15)); q.loc[bad, ["ya", "na"]] = np.nan
        books[k] = Book(q, ["ya", "na"]); rule[k] = json.loads((CACHE / "settlement_bo2" / f"{m['slug']}.json").read_text(encoding="utf-8")).get("settlement")
        rule[k + "_q"] = m["question"]
    stat.append({"title": e["title"], "sim": round(c[0], 2), "oe": c[1] is not None and c[0] >= 0.72, "quotes": min(int((~np.isnan(b.v[:, 0])).sum()) for b in books.values()),
                 "settled": {k: x for k, x in rule.items() if not k.endswith("_q")}})
    if not stat[-1]["oe"] or stat[-1]["quotes"] == 0:
        continue
    r = c[1]; asof = r.start.floor("D") - pd.Timedelta(days=1)
    mu = pd.DataFrame({"team_a": [r.team_a], "team_b": [r.team_b], "start": [r.start], "best_of": [2], "league": [r.league]})
    f = Path("data/processed") / f"bo2_pred_{norm(e['title']).replace(' ', '_')}_{r.start:%m%d}.json"
    if SHARD:  # "k/n": only make this shard's predictions (one model fit per series)
        k, n_ = map(int, SHARD.split("/")); 
        if asof.day % n_ == k and not f.exists():
            with contextlib.redirect_stdout(io.StringIO()):
                pr = L.predict(L.features_for(mu, asof, games, tg, pg), MODELS.setdefault(asof, None) or MODELS.update({asof: L.final_model(asof, gf)}) or MODELS[asof], {}, shape)
            f.write_text(pr[["team_a", "p_game_a"]].to_json(orient="columns"), encoding="utf-8")
            print("predicted", e["title"], flush=True)
        continue
    pr = pd.read_json(f)
    if not len(pr):
        stat[-1]["quotes"] = "no features"; continue
    pg_a = float(pr.p_game_a.iloc[0]) if pr.team_a.iloc[0] == r.team_a else 1 - float(pr.p_game_a.iloc[0])
    pw = wdl(np.array([pg_a]))[0]
    prob = {"draw": pw[1]}
    for k in books:
        if k != "draw":  # "Will X win ..." names the team
            nm = norm(rule[k + "_q"].split("Will ")[1].split(" win the")[0])
            prob[k] = pw[0] if sim(nm, norm(r.team_a_name)) >= sim(nm, norm(r.team_b_name)) else pw[2]
    tt = grid(r.start, last.get(r.series_id)); t = ns(tt)
    if not len(t):
        continue
    w = coef[r.start.strftime("%Y-%m")]; ks = list(books)
    Q = {k: books[k].at(t) for k in ks}; QE = {k: books[k].at(t + 2 * MIN) for k in ks}
    mid = np.array([(Q[k][:, 0] + 1 - Q[k][:, 1]) / 2 for k in ks])
    bl = np.array([sig(w[0] * _logit(mid[i]) + w[1] * _logit(prob[k])) for i, k in enumerate(ks)]); bl /= bl.sum(0)
    best = None
    for i, k in enumerate(ks):
        for side, col in (("yes", 0), ("no", 1)):
            p = bl[i] if side == "yes" else 1 - bl[i]; ask = Q[k][:, col]; sc = ask + taker_fee(ask, 0.11)
            ok = np.flatnonzero((p - sc >= 0.06) & (sc > 0.02) & (sc < 0.98))
            if len(ok) and (best is None or (ok[0], -(p - sc)[ok[0]]) < best[0]):
                z = ok[0]; ea = QE[k][z, col] + 0.01; y = float(rule[k]); y = y if side == "yes" else 1 - y
                best = ((z, -(p - sc)[z]), None if not 0 < ea < 1 else {"series_id": r.series_id, "outcome": "draw" if k == "draw" else "team", "side": side,
                        "p": p[z], "cost": ea + taker_fee(ea, 0.11), "won": y, "title": e["title"]})
    if best and best[1]:
        out.append(best[1])
if SHARD:
    raise SystemExit(0)
print(pd.DataFrame(stat).to_string())
b = pd.DataFrame(out)
print(f"H40: {len(ev)} listed, {sum(s['oe'] for s in stat)} linked to OE")
if len(b):
    print(b.drop(columns="series_id").round(3).to_string()); show("ALL (descriptive)", b)
