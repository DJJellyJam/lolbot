"""End-to-end dry run of the LIVE paths (fetch, map, guard, price, log, settle) on a past moment.

The venues' raw 2026 responses are replayed through the live fetchers with the clock set back
(unlike `live picks --simulate`, which skips the fetchers, schedule and guards). Everything is
written to a temporary folder; nothing in data/ changes. No network.

    python scripts/dry_run_live.py 2026-08-05T06:03 [--steps 2]
"""
import argparse, contextlib, io, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import lolbot.live as L
from lolbot.backtest import kalshi_fee
from lolbot.evaluate import MAJOR_LEAGUES
from lolbot.polyus import taker_fee

ap = argparse.ArgumentParser(); ap.add_argument("when"); ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--strategy", default="data/paper/strategy.json", help="strategy file to test (model, reference, weights)")
ap.add_argument("--force-bo2", default=None, help="team whose matches the schedule should call Bo2 (guard test)")
a = ap.parse_args()
NOW = [pd.Timestamp(a.when, tz="UTC")]
MK, LP = Path("data/markets"), Path("data/leaguepedia")
win = lambda d, c="ts": d[(d[c] > NOW[0] - pd.Timedelta(hours=1)) & (d[c] < NOW[0] + pd.Timedelta(hours=2))]
kraw = json.loads((MK / "cache/kalshi_markets_KXLOLGAME.json").read_text(encoding="utf-8"))
new = [m for m in kraw if m["open_time"] >= "2026-04"]  # older texts give a date only
unread = [m["ticker"] for m in new if L.kalshi_start(m)[1] != "rules"]
print(f"start time readable in the rules text of {len(new) - len(unread)} of {len(new)} Kalshi markets since April; not: {unread[:4]}")
assert len(unread) < 0.02 * len(new), "Kalshi's rules text no longer matches price_logger._TOTAL_RE"
kq = win(pd.read_parquet(MK / "kalshi_game_minute.parquet")).sort_values("ts")
uq = win(pd.read_parquet(MK / "polyus_prices.parquet")).sort_values("ts")
uev = json.loads((MK / "cache/polyus/events.json").read_text(encoding="utf-8"))
final = {m["ticker"]: m for m in kraw}
T = lambda s: pd.Timestamp(s) if s else pd.NaT


def last(d, key, val):
    x = d[(d[key] == val) & (d.ts <= NOW[0])]
    return x.iloc[-1] if len(x) else None


def fake_get(url, params=None):
    p = params or {}
    if "gamma-api" in url:
        return []
    if url.endswith("/markets") and "kalshi" in url:
        out = []
        for m in kraw:
            if not (T(m["open_time"]) <= NOW[0] < T(m["close_time"])):
                continue
            q = last(kq, "ticker", m["ticker"])
            out.append({**m, "status": "active", "result": "", "yes_bid_dollars": None if q is None or np.isnan(q.bid) else f"{q.bid:.4f}",
                        "yes_ask_dollars": None if q is None or np.isnan(q.ask) else f"{q.ask:.4f}"})
        return {"markets": out, "cursor": ""}
    if "/orderbooks?" in url:
        import urllib.parse as U
        return {"orderbooks": [{"ticker": k, **fake_get(f"x/kalshi/markets/{k}/orderbook")} for k in U.parse_qs(U.urlparse(url).query)["tickers"] if last(kq, "ticker", k) is not None]}
    if url.endswith("/orderbook"):  # made-up sizes: 100 at the quote, 50 a cent worse, 25 two cents worse
        q = last(kq, "ticker", url.rsplit("/", 2)[1]); c = lambda b: [[f"{b - i / 100:.4f}", f"{100 / 2 ** i:.2f}"] for i in range(3)]
        return {"orderbook_fp": {"yes_dollars": c(q.bid), "no_dollars": c(1 - q.ask)}}
    if "kalshi" in url:
        return {"market": final[url.rsplit("/", 1)[1]]}
    if url.endswith("/v1/events"):
        def bbo(s):
            q = last(uq, "market", s)
            return {} if q is None else {"bestBidQuote": {"value": f"{1 - q.no_ask:.4f}"}, "bestAskQuote": {"value": f"{q.yes_ask:.4f}"}}
        ev = [{**e, "markets": [{**m, "closed": False, **bbo(m["slug"])} for m in e.get("markets") or []]} for e in uev
              if T(e["createdAt"]) <= NOW[0] and T(e.get("startTime")) > NOW[0]]
        return {"events": ev[p.get("offset", 0):p.get("offset", 0) + 50]}
    slug, what = url.rsplit("/", 2)[1:]
    if what == "bbo":
        q = last(uq, "market", slug)
        return {"marketData": {} if q is None else {"bestAsk": {"value": f"{q.yes_ask:.4f}"}, "bestBid": {"value": f"{1 - q.no_ask:.4f}"}}}
    if what == "book":
        q = last(uq, "market", slug); v = lambda x, s: [{"px": {"value": f"{x + s * i / 100:.4f}"}, "qty": f"{100 / 2 ** i:.2f}"} for i in range(3)]
        return {"marketData": {"bids": v(1 - q.no_ask, -1), "offers": v(q.yes_ask, 1)}}
    for k in ("settlement", "settlement_bo2"):
        f = MK / f"cache/polyus/{k}/{slug}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
    raise RuntimeError("no settlement cached for " + slug)


tmp = Path(tempfile.mkdtemp(prefix="lolbot_dry_"))
(tmp / "data").mkdir(); shutil.copytree(LP, tmp / "data/leaguepedia"); (tmp / "paper").mkdir()
shutil.copy(a.strategy, tmp / "paper/strategy.json"); CFG = json.loads(Path(a.strategy).read_text(encoding="utf-8")); MODEL = CFG.get("model", "trpr")
print("primary model:", MODEL, "| reference:", (CFG.get("reference") or {}).get("model"))
sc = pd.read_parquet(LP / "schedule.parquet"); sc["start"] = pd.to_datetime(sc.start, utc=True)
sc = sc[(sc.start >= NOW[0].floor("D") - pd.Timedelta(days=10)) & (sc.start < NOW[0].floor("D") + pd.Timedelta(days=4))].copy()
sc.loc[sc.start > NOW[0] - pd.Timedelta(hours=3), ["Winner", "Team1Score", "Team2Score"]] = None  # not played yet
if a.force_bo2:
    sc.loc[(sc.Team1 == a.force_bo2) | (sc.Team2 == a.force_bo2), "BestOf"] = "2"
sc.to_parquet(tmp / "data/leaguepedia/schedule_recent.parquet", index=False)
(tmp / "data/leaguepedia/schedule_recent.json").write_text(json.dumps({"refreshed": NOW[0].isoformat()}))
L.ROOT, L.PAPER, L._get, L._clock = tmp, tmp / "paper", fake_get, lambda: NOW[0]
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {info}")


# The price logger on the same responses, then the first-market check (part M, B2)
from lolbot import first_market as F, price_logger as PL
PL.get_json, PL.DEPTH_PAUSE, PL.KALSHI_SERIES = (lambda url, params=None, retries=2: fake_get(url, params)), 0, ["KXLOLGAME"]
stamp = f"{NOW[0]:%Y-%m-%dT%H:%M:%SZ}"; rows = PL.kalshi_snapshot(stamp) + PL.polymarket_us_snapshot(stamp); PL.update_index(rows, {}, stamp)
(tmp / "data/prices").mkdir(); (tmp / f"data/prices/{stamp[:10]}.jsonl").write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
F.ROOT = tmp
print(F.run(NOW[0], tmp / "data/prices", pd.Timestamp("2026-01-01", tz="UTC"))); fm = json.loads(F.state_file().read_text())
for v in ("kalshi", "polyus"):
    for c in fm[v]["stage1"]["checks"]:
        print(f"    {v}: {'ok' if c['ok'] else 'FAIL'} {c['check']} {c['info'][:150]}")

res = None
for i in range(a.steps):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = L.picks(0.5, 48, 100.0)
    print(f"\n== {NOW[0]:%Y-%m-%d %H:%M} ==")
    print("\n".join(x for x in buf.getvalue().splitlines() if ":" in x and "2026-" not in x[60:]))
    res = r if res is None else res
    NOW[0] += pd.Timedelta(minutes=10)
r = res
print("\nrows by venue:", r.venue.value_counts().to_dict(), "| guards:", {g: int(r[g].sum()) for g in ("opener", "reg_bo5", "busy_team", "stale_team", "bo2", "unconfirmed", "major", "bo_unknown", "started", "guard_failed")})
p = r[r.pick]
print(p[["venue", "team", "vs", "league", "best_of", "lead_h", "p_model", "market_mid", "yes_cost", "alt_route_cost", "route", "cost", "edge", "stake"]].to_string())
k, u = r[r.venue == "kalshi"], r[r.venue == "polyus"]
check("markets from both venues", len(k) and len(u), f"kalshi {len(k)}, polyus {len(u)}")
check("Kalshi fee and cost", np.allclose(k.yes_cost, k.ask + kalshi_fee(k.ask.to_numpy()), atol=1e-3))
f = u[u.outcome_index == 0]
check("Polymarket US fee and cost, YES", np.allclose(f.yes_cost, f.ask + taker_fee(f.ask), atol=2e-3))
f = u[u.outcome_index == 1]
check("Polymarket US fee and cost, NO", np.allclose(f.yes_cost, 1 - f.bid + taker_fee(1 - f.bid), atol=2e-3))
check("entry is the cheaper route", bool((k.cost <= k[["yes_cost", "alt_route_cost"]].min(axis=1) + 1e-3).all()), f"{int((k.route != 'direct').sum())} of {len(k)} rows via NO on the opponent")
if a.force_bo2:
    f = r[(r.team == a.force_bo2) | (r.vs == a.force_bo2)]
    check("Bo2 guard blocks a forced Bo2", len(f) and bool(f.bo2.all()) and not f.pick.any(), f"{len(f)} rows, edges up to {f.edge.max():.3f}")
g = p[["opener", "reg_bo5", "busy_team", "stale_team", "bo2", "unconfirmed", "major", "bo_unknown", "started", "guard_failed"]].any(axis=1)
check("no pick breaks a guard", not g.any())
check("half stake beyond 24 h", np.allclose(p.stake, ((0.125 * p.edge / (1 - p.yes_cost)).clip(0, .025) * np.where(p.lead_h > 24, 50, 100)), atol=0.02), f"{int((p.lead_h > 24).sum())} early picks")
z = k.dropna(subset=["p_model"])  # a Bo2 has no two-way probability
z = z.merge(z, left_on=["event", "team"], right_on=["event", "vs"])
check("team probabilities sum to 1", len(z) and np.allclose(z.p_model_x + z.p_model_y, 1, atol=1e-3))
lr = pd.read_parquet(f"data/processed/live_replay_preds{'' if MODEL == 'trpr' else '_' + MODEL}.parquet"); mt = pd.read_parquet(MK / "matched.parquet")
mt = mt[(mt.venue == "kalshi") & mt.series_id.notna()].drop_duplicates("market").set_index("market")
j = k.assign(sid=k.market.map(mt.series_id), key=k.market.map(mt.oe_team_key)).merge(lr, left_on="sid", right_on="series_id")
d = (j.p_model - np.where(j.key == j.team_a, j.p_series_a, 1 - j.p_series_a)).abs()
if len(d) and d.max() > 0.1:
    print("  largest differences:"); print(j.assign(diff=d)[["team", "vs", "league", "best_of", "lead_h", "p_model", "diff", "sid", "start"]].sort_values("diff").tail(4).to_string())
check("model agrees with the archived live predictions", len(d) == 0 or d.median() < 0.03, f"median difference {d.median():.3f}, max {d.max():.3f}, n {len(d)}" if len(d) else "none to compare")
lines = lambda n: [json.loads(x) for x in (tmp / "paper" / n).read_text(encoding="utf-8").splitlines()] if (tmp / "paper" / n).exists() else []
pk = lines("picks.jsonl"); keys = [(x["venue"], x["event"]) for x in pk]
check("one pick per venue and series over repeated runs", len(keys) == len(set(keys)), f"{len(keys)} logged")
cons = lines("considered.jsonl"); ck = [(x["kind"], x["venue"], x["event"] if x["kind"] == "pick" else x["market"] + x["team"]) for x in cons]
check("considered.jsonl has no duplicates over repeated runs", len(ck) == len(set(ck)), f"{len(ck)} rows, {sum(x['kind'] == 'pick' for x in cons)} picks")
w = r[(r.lead_h >= 5.5) & (r.lead_h < 6.5)]
check("every series 5.5-6.5 h ahead is logged once", len(w) <= sum(x["kind"] == "all_series" for x in cons), f"{len(w)} rows in the window at the first run")
new = ("kalshi_live", "kalshi_mid", "market_age_h", "price", "usd_0c", "usd_1c", "usd_2c")
check("picks carry the part L fields", all(k in x for x in pk for k in new) and all(x["usd_0c"] is not None for x in pk))
check("dollars at the signal price", all(abs(x["usd_0c"] - 100 * x["price"]) < 0.6 and x["usd_0c"] < x["usd_1c"] < x["usd_2c"] for x in pk))
check("kalshi_live agrees with the Kalshi quotes", all(x["kalshi_live"] for x in pk if x["venue"] == "kalshi"), f"Polymarket US picks with Kalshi quoting: {sum(bool(x['kalshi_live']) for x in pk if x['venue'] == 'polyus')} of {sum(x['venue'] == 'polyus' for x in pk)}")
sh = lines("shadow_picks.jsonl")
slept = []
n2 = L.fill_check(sleep=lambda s: (slept.append(s), NOW.__setitem__(0, NOW[0] + pd.Timedelta(seconds=s))))
fl = lines("picks_fills.jsonl")
check("every pick is looked at again, once", len(fl) == len(pk) and L.fill_check(sleep=lambda s: 1 / 0) == 0, f"{len(fl)} picks, {n2} rows with shadows and reference, waited {sum(slept):.0f} s, status {pd.Series([x['status'] for x in fl]).value_counts().to_dict()}")
check("second price, cost and dollars are logged", all(x["status"] != "ok" or (x["cost_2m"] > x["price_2m"] and x["usd_0c_2m"] > 0) for x in fl) and all(x["delay_s"] >= 120 for x in fl))
if CFG.get("reference"):
    rp, rc = lines("reference_picks.jsonl"), lines("reference_considered.jsonl")
    rk = [(x["venue"], x["event"]) for x in rp]
    check("reference model: own picks, one per venue and series", len(rk) == len(set(rk)), f"{len(rk)} picks, {len(set(rk) & set(keys))} of them also picked by the primary")
    six = lambda c: {(x["venue"], x["market"], x["team"]): x["p_model"] for x in c if x["kind"] == "all_series"}
    p1, p2 = six(cons), six(rc); same = [k for k in p1 if k in p2 and p1[k] is not None and p2[k] is not None]
    check("reference model: same all-series rows, its own probabilities", set(p1) == set(p2) and (not same or any(p1[k] != p2[k] for k in same)), f"{len(p1)} rows, mean difference {np.mean([abs(p1[k] - p2[k]) for k in same]) if same else 0:.3f}")
from lolbot import input_check as IC
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    code = IC.reproduce(tmp / "paper")
check("every logged number can be recomputed from its stored inputs and model", code == 0 and len(lines("inputs.jsonl")) > 0, buf.getvalue().splitlines()[0])
al = lines("../data/status/input_alarms.jsonl"); print("  input alarms:", len(al), [f"[{x['model']}] {x['match']}: {x['why']}" for x in al][:4], "| model files", len(list((tmp / "paper/models").glob("*.gz"))), f"{sum(f.stat().st_size for f in (tmp / 'paper/models').glob('*.gz')) / 1e3:.0f} KB")
check("no pick has an input alarm", not any(x["input_alarm"] for x in pk + sh))
check("shadow book: majors only, never a pick", all(x["major"] and not x["pick"] and x["venue"] == "polyus" for x in sh), f"{len(sh)} rows {[x['book'] for x in sh]}")
NOW[0] += pd.Timedelta(days=4)
with contextlib.redirect_stdout(io.StringIO()):  # its output holds returns of 2026 matches: not looked at
    L.settle(); L.settle("reference_picks", "reference_settled")
s = lines("settled.jsonl")
check("settled rows carry the second price", all("cost_2m" in x and x["fill"] in ("ok", "no offer", "not read") for x in s))
if CFG.get("reference"):
    check("reference model: every pick settles", len(lines("reference_settled.jsonl")) == len(rp))
check("every pick settles", len(s) == len(pk), f"{len(s)} of {len(pk)}")
won = {m: (final[m]["result"] == "yes") for m in final}
check("settled result matches the venue", all(bool(x["won"]) == won[x["market"]] for x in s if x["venue"] == "kalshi" and not x["void"]))
need = lambda v, n: next(c["ok"] for c in fm[v]["stage1"]["checks"] if c["check"].startswith(n))
check("first-market check sees logger, book, mapping, start, model and cost on both venues",
      all(need(v, n) for v in ("kalshi", "polyus") for n in ("price logger", "full order", "best offer", "teams mapped", "start time", "model prob", "cost", "guards", "Kalshi quoting")))
shutil.rmtree(tmp)
print("\nDRY RUN", "PASSED" if not bad else f"FAILED ({bad} checks)")
sys.exit(1 if bad else 0)
