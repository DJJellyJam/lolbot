"""Second half of scripts/rehearsal_2027.py: the live picks at one simulated moment, and the checks. Runs on the sandbox's code."""
import shutil, contextlib, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import lolbot.live as L
from lolbot import bmodel
from lolbot.gbm import feature_frame

box, st, now = Path(sys.argv[1]), int(sys.argv[2]), pd.Timestamp(sys.argv[3], tz="UTC")
assert L.ROOT.resolve() == box.resolve(), "not running on the sandbox"
S, bad = box / f"state{st}", 0
from lolbot import extra_features, lineup_guess
if (S / "appear.pkl").exists():
    lineup_guess.PROC = S
L.PROC, bmodel.PROC, extra_features.PROC = S, S, S  # this state's tables; files the state doesn't hold come from the sandbox
for n in ("trpr_model.txt", "trprroster_series_preds.parquet", "hybrid_tuning.csv"):
    if (box / "data/processed" / n).exists() and not (S / n).exists():
        (S / n).write_bytes((box / "data/processed" / n).read_bytes())
for n in ("schedule_recent.parquet", "schedule_recent.json", "bridge_maps.json", "team_aliases.json"):
    (box / "data/leaguepedia" / n).write_bytes((S / n).read_bytes())
m = pd.read_parquet(box / "matches.parquet")
paper = box / f"paper{st}"
paper.mkdir(exist_ok=True)
for f in paper.iterdir():
    shutil.rmtree(f) if f.is_dir() else f.unlink()
(paper / "strategy.json").write_bytes((box / "data/paper/strategy.json").read_bytes())
L.PAPER, L._clock = paper, lambda: now


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {info}", flush=True)


# ---- the data
g = pd.read_parquet(S / "games.parquet")
new = g[g["date"] >= pd.Timestamp("2027-01-01", tz="UTC")]
fin = m[m["start"] < now - pd.Timedelta(hours=4)]
want = int(sum(sum(x) for x in fin["score"]))
minute = lambda d: d["date"].dt.round("min").astype(str) + "|" + d["blue_name"]
dup = int(minute(new).duplicated().sum())
lost = want - minute(new).nunique()
all_dup = g.assign(k=[frozenset(x) for x in zip(g["blue_key"], g["red_key"])]).sort_values("date")
near = all_dup.groupby("k")["date"].diff() < pd.Timedelta(minutes=5)
print(f"  2027 games played {want}, in the data {len(new)} ({int(new['gameid'].str.startswith('lp:').sum())} stand-in), missing {lost}; patches {sorted(new['patch'].dropna().unique())}")
check("no game counted twice", dup == 0 and int(near[all_dup['date'] > '2026-12-15'].sum()) == 0, f"{dup} in 2027, {int(near[all_dup['date'] > '2026-12-15'].sum())} since December 15")
check("patch numbers continue OE's", new["patch"].dropna().between(16, 18).all() and g.loc[g["date"] > "2026-12-01", "patch"].between(16, 18).all())
for n in ("bavg_features", "game_features"):
    check(f"{n} covers every game", len(pd.read_parquet(S / f"{n}.parquet", columns=["gameid"])) == len(g))

# ---- the picks
up = m[(m["start"] > now + pd.Timedelta(minutes=30)) & (m["start"] < now + pd.Timedelta(hours=48))]
q = lambda x: (round(x - .02, 2), round(x + .02, 2))
K, U = [], []
for r in up.itertuples(index=False):
    for t, o, p in ((r.a, r.b, r.mid), (r.b, r.a, 1 - r.mid)):
        K.append(dict(venue="kalshi", market=f"K-{r.id}-{t}", event=f"K-{r.id}", team=t, league_text=None, start=r.start, bid=q(p)[0], ask=q(p)[1], best_of=None, opened=None, opponent=o))
    U.append(dict(venue="polyus", market=f"U-{r.id}", event=f"U-{r.id}", team=r.a, opponent=r.b, league_text=None, start=r.start, bid=q(r.mid)[0], ask=q(r.mid)[1], p_mkt=r.mid, best_of=None, opened=None))
L.open_kalshi, L.open_polyus, L.open_polymarket = (lambda: pd.DataFrame(K)), (lambda: pd.DataFrame(U)), pd.DataFrame
seen, orig = {}, L.features_for


def spy(*a, **k):
    seen["lineup" if k.get("guess") else k.get("model", "trpr")] = f = orig(*a, **k)
    return f


L.features_for = spy
L._get = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no network in the rehearsal"))
af = L.input_check.alarm_file()
af.unlink(missing_ok=True)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    res = L.picks(.5, 48, 100.0, include_openers=False)
txt = buf.getvalue()
(S / "alarms.jsonl").write_bytes(af.read_bytes() if af.exists() else b"")
print("   |", "\n   | ".join(x for x in txt.splitlines() if x.startswith(("open match", "starting", "unmapped", "mapping", "freshness", "busy", "reference", "logged", "WARNING", "input"))))
check("reference model ran", "ERROR" not in txt)
if json.loads((paper / "strategy.json").read_text(encoding="utf-8")).get("lineup_shadow"):
    check("line-up shadow ran", "lineup" in seen and "line-ups differ" in txt, next((x for x in txt.splitlines() if x.startswith("lineup shadow")), ""))
F = seen["bavg"]
names = pd.read_parquet(S / "team_games.parquet", columns=["team_key", "teamname"]).drop_duplicates("team_key", keep="last").set_index("team_key")["teamname"]
print(f"  matches ahead {len(up)}, predicted {len(F)}")
have = set(new["blue_name"]) | set(new["red_name"])
fresh = {t for t in ("OpTic Gaming", "Trace Esports", "Xi Lai Gaming") if t not in have}
skipped = set()
got = {(frozenset((r["team"], r["vs"]))) for _, r in res.iterrows()} if len(res) else set()
for r in up.itertuples(index=False):
    if frozenset((r.a, r.b)) not in got:
        skipped.add((r.a, r.b))
# Two more teams can't be recognised, on purpose: no game in 180 days (live.team_index), and a new team whose games are split between its
# provisional id and the id OE just gave it (until the next update).
_t = pd.read_parquet(S / "team_games.parquet", columns=["team_key", "teamname", "date"])
_t = _t[(_t["date"] < now) & (_t["date"] >= now - pd.Timedelta(days=180))]
idle = {t for x in skipped for t in x if t not in set(_t["teamname"])}
split = {t for x in skipped for t in x if (k := set(_t.loc[_t["teamname"] == t, "team_key"])) and f"name:{t}" in k and len(k) > 1}
check("only teams that can't be known yet are skipped", all(set(x) & (fresh | idle | split) for x in skipped),
      f"{len(skipped)} matches; no game yet {sorted(fresh)}, none in 180 days {sorted(idle - fresh)}, two ids until the next update {sorted(split)}" if skipped else "")
# inputs against the training rows of 2024-26
tr = bmodel.training_features()
tr = tr[tr["date"] >= pd.Timestamp("2024-01-01", tz="UTC")]
worst = []
for mem in bmodel.MEMBERS:
    X, _ = bmodel._xy(F, mem)
    B, _ = bmodel._xy(tr, mem)
    miss, base = X.isna(), B.isna().mean()
    worst += [(mem, c, int(miss[c].sum()), round(float(base[c]), 3)) for c in X.columns if miss[c].any()]
    lo, hi = B.quantile(.0005), B.quantile(.9995)
    out = ((X < lo) | (X > hi)).sum()
    print(f"  {mem}: outside the middle 99.9% of 2024-26:", {c: int(n) for c, n in out.items() if n} or "none")
print("  missing inputs (member, input, matches, backtest share):", sorted({x[1:] for x in worst}) or "none")
alarms = {(d["model"], d["match"]): d["why"] for d in (json.loads(x) for x in (S / "alarms.jsonl").read_text(encoding="utf-8").splitlines())} if (S / "alarms.jsonl").exists() else {}
print(f"  input alarms: {len(alarms)}")
for (mod, mt), w in alarms.items():
    print(f"     [{mod}] {mt}: {' | '.join(w)[:230]}")
Xa, _ = bmodel._xy(F, "lgb")
rare = [c for c in Xa.columns if B[c].isna().mean() < .01]
hole = {f"{names.get(a, a)} vs {names.get(b, b)} {s:%Y-%m-%d %H:%M}" for a, b, s, h in zip(F["team_a"], F["team_b"], F["start"], Xa[rare].isna().any(axis=1)) if h}
check("every match with a normally present input missing raised the alarm", hole <= {mt for mod, mt in alarms if mod == "bavg"}, f"{len(hole)} matches")
check("no pick with an input alarm", not (res["pick"] & res["input_alarm"]).any())
one = res[res["venue"] == "kalshi"].drop_duplicates("event")
ex = one[~one["p_model"].between(.04, .96)]
rf = [json.loads(x) for x in (paper / "reference_considered.jsonl").read_text(encoding="utf-8").splitlines()] if (paper / "reference_considered.jsonl").exists() else []
check("every guard could run", not res["guard_failed"].any() and "PROBLEM" not in txt and "ERROR: paper" not in txt)
check("no missing probability", len(res) and res["p_model"].notna().all())
print(f"  model probability: {one['p_model'].min():.3f} to {one['p_model'].max():.3f}; beyond 4-96%: {[(r.team, r.vs, r.p_model) for r in ex.itertuples()]}")
newt = one[one["team"].isin({"OpTic Gaming", "Trace Esports", "Xi Lai Gaming"}) | one["vs"].isin({"OpTic Gaming", "Trace Esports", "Xi Lai Gaming"})]
print("  new teams:", [(r.team, r.vs, r.p_model) for r in newt.itertuples()])
check("season-opener guard blocks every pick", not res["pick"].any(), f"{len(res)} rows, all openers: {bool(res['opener'].all())}")
# teams that lost a finished match must be blocked
if lost > 0:
    idx = L.team_index(pd.read_parquet(S / "team_games.parquet"), now)
    k = {t: L.map_team(t, idx)[0] for t in set(fin["a"]) | set(fin["b"])}
    inn = set(minute(new))
    miss = {t for r in fin.itertuples(index=False) if (str(r.start.round("min")) + "|" + r.a) not in inn for t in (r.a, r.b)}
    x = res[res["team"].isin(miss) | res["vs"].isin(miss)]
    check("teams with a missing match are blocked by the freshness guard", bool(x["stale_team"].all()), f"{len(miss)} teams, {len(x)} rows")
# weights and calibration
cfg = json.loads((paper / "strategy.json").read_text(encoding="utf-8"))
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
for v in ("kalshi", "polyus"):
    r, w = res[res["venue"] == v], cfg["venues"][v]
    check(f"{v}: blend weights of strategy.json are used", np.allclose(r["p_blend"], 1 / (1 + np.exp(-(w["w_market"] * lg(r["market_mid"]) + w["w_model"] * lg(r["p_model"])))), atol=3e-4), f"{w['w_market']:.4f} / {w['w_model']:.4f}")
tg, pg = pd.read_parquet(S / "team_games.parquet"), pd.read_parquet(S / "player_games.parquet")
# yearly reset: the same pairs just before and just after New Year, same data
if st == 0:
    mu = F[["team_a", "team_b", "best_of", "league"]].drop_duplicates(["team_a", "team_b"])
    a, b = (orig(mu.assign(start=pd.Timestamp(t, tz="UTC")), now, g, tg, pg, model="bavg") for t in ("2026-12-31T23:00", "2027-01-01T01:00"))
    a2, b2 = (orig(mu.assign(start=pd.Timestamp(t, tz="UTC")), now, g, tg, pg, model="trpr") for t in ("2026-12-31T23:00", "2027-01-01T01:00"))
    for n, x, y, c in (("lgb", a, b, "rating_lgb"), ("logit", a, b, "rating_logit"), ("reference", a2, b2, "diff_rating")):
        k = float((x[c] * y[c]).sum() / (x[c] ** 2).sum())
        check(f"yearly reset, {n}: rating gaps shrink", .3 < k < .9 and np.corrcoef(x[c], y[c])[0, 1] > .8, f"to {k:.0%} of their December size, {len(x)} matches")
F.assign(state=st).drop(columns=["lineup_a", "lineup_b"]).to_parquet(S / "features_seen.parquet")
res.to_parquet(S / "picks_seen.parquet")
with contextlib.redirect_stdout(io.StringIO()) as o:
    code = L.input_check.reproduce(paper)
check("logged numbers can be recomputed", code == 0, o.getvalue().splitlines()[0])
sys.exit(1 if bad else 0)
