"""Week replay, step 2: the real live code (fetch, map, guards, models, price, log) every 10 minutes, on the tables of states.py and the venues' archived
quotes. PICKS ONLY: nothing is settled, no win, return or closing price is computed.

    python scripts/replay/week.py run 0/5        # one fifth of the runs, in time order -> data/replay/rows/
    python scripts/replay/week.py exact          # a sample of runs again without the shortcut below: must be identical
    python scripts/replay/week.py log            # the runs' picks through live.log_track, in order -> data/replay/paper

Shortcuts: between two updates of the data a match's prediction can't change, so it is computed once per match and table state; the similarity of
two names is computed once per table state (`exact` runs without either and compares).
"""
import contextlib, io, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import lolbot.live as L
from lolbot import bmodel, extra_features, freshguard
R, MK, LP = ROOT / "data" / "replay", ROOT / "data" / "markets", ROOT / "data" / "leaguepedia"
A, Z = pd.Timestamp("2026-08-01", tz="UTC"), pd.Timestamp("2026-08-10", tz="UTC")
TICKS = pd.date_range(A + pd.Timedelta(minutes=3), Z, freq="10min", inclusive="left")
RESULT = pd.Timedelta(minutes=15)
NOW = [A]
T = lambda s: pd.Timestamp(s) if s else pd.NaT


class Venues:
    """The venues' answers at NOW from the archive. Kalshi's minute rows exist only when something changed: the last one stands until the next."""

    def __init__(self):
        lo, hi = A - pd.Timedelta(days=5), Z + pd.Timedelta(hours=1)
        rd = lambda n: (lambda d: d[(d.ts >= lo) & (d.ts < hi)].sort_values("ts"))(pd.read_parquet(MK / n))
        t = lambda s: pd.DatetimeIndex(s).as_unit("ns").asi8
        self.k = {m: (t(d.ts), d[["bid", "ask"]].to_numpy(float)) for m, d in rd("kalshi_game_minute.parquet").groupby("ticker")}
        self.u = {m: (t(d.ts), d[["yes_ask", "no_ask"]].to_numpy(float)) for m, d in rd("polyus_prices.parquet").groupby("market")}
        ok = lambda a, b: pd.notna(a) and a < Z and pd.notna(b) and b > A
        self.kraw = [(T(m["open_time"]), T(m["close_time"]), {**m, "status": "active", "result": "", "settlement_value_dollars": None})
                     for m in json.loads((MK / "cache/kalshi_markets_KXLOLGAME.json").read_text(encoding="utf-8")) if ok(T(m["open_time"]), T(m["close_time"]))]
        self.uev = [(T(e["createdAt"]), T(e.get("startTime")), {**e, "markets": [{**m, "closed": False} for m in e.get("markets") or []]})
                    for e in json.loads((MK / "cache/polyus/events.json").read_text(encoding="utf-8")) if ok(T(e["createdAt"]), T(e.get("startTime")))]

    @staticmethod
    def at(book, m, max_min=None):
        if m not in book:
            return None
        t, v = book[m]; now = NOW[0].value if NOW[0].unit == "ns" else NOW[0].as_unit("ns").value
        i = np.searchsorted(t, now, side="right") - 1
        return None if i < 0 or (max_min and now - t[i] > max_min * 60e9) else v[i]

    def get(self, url, params=None):
        p, s = params or {}, lambda x: None if x is None or np.isnan(x) else f"{x:.4f}"
        if "gamma-api" in url:
            return []
        if url.endswith("/markets") and "kalshi" in url:
            out = []
            for a, b, m in self.kraw:
                if a <= NOW[0] < b:
                    q = self.at(self.k, m["ticker"])
                    out.append({**m, "yes_bid_dollars": s(q[0]) if q is not None else None, "yes_ask_dollars": s(q[1]) if q is not None else None})
            return {"markets": out, "cursor": ""}
        if url.endswith("/v1/events"):
            ev = [e for a, b, e in self.uev if a <= NOW[0] < b]
            return {"events": ev[p.get("offset", 0):p.get("offset", 0) + 50]}
        if url.endswith("/bbo"):
            q = self.at(self.u, url.rsplit("/", 2)[1], 10)
            return {"marketData": {} if q is None or np.isnan(q).any() else {"bestAsk": {"value": s(q[0])}, "bestBid": {"value": s(1 - q[1])}}}
        raise RuntimeError("no order book in the archive")


class World:
    """Points the live code at the tables and the schedule of a moment."""

    def __init__(self):
        p = pd.read_parquet(R / "plan.parquet")
        self.ready, self.names, self.kind = p["ready"].tolist(), p["name"].tolist(), p["kind"].tolist()
        s = pd.read_parquet(LP / "schedule.parquet"); s["start"] = pd.to_datetime(s["start"], utc=True)
        g = pd.read_parquet(LP / "sb_games.parquet", columns=["MatchId", "DateTime_UTC", "Gamelength_Number"])
        g["end"] = g["DateTime_UTC"] + pd.to_timedelta(pd.to_numeric(g["Gamelength_Number"], errors="coerce").fillna(40), unit="m")
        s = s[(s["start"] >= A - pd.Timedelta(days=12)) & (s["start"] < Z + pd.Timedelta(days=5))]
        s["known"] = s["MatchId"].map(g.groupby("MatchId")["end"].max()).fillna(s["start"] + pd.Timedelta(hours=3)) + RESULT
        self.sched = s.assign(FF=None, IsNullified=None)
        self.box = R / f"live_{os.getpid()}"; (self.box / "data/leaguepedia").mkdir(parents=True, exist_ok=True); (self.box / "data/status").mkdir(exist_ok=True)
        (self.box / "data/leaguepedia/team_aliases.json").write_bytes((LP / "team_aliases.json").read_bytes())
        rc = pd.read_parquet(LP / "roster_changes.parquet"); self.rc = rc
        rc.to_parquet(self.box / "data/leaguepedia/roster_changes.parquet", index=False)
        L.ROOT = freshguard.ROOT = self.box; L.PAPER = R / "paper"; L._clock = lambda: NOW[0]
        self.mem, self.read0 = {}, pd.read_parquet
        pd.read_parquet = self.read
        self.state = None
        cfg = json.loads((ROOT / "data/paper/strategy.json").read_text(encoding="utf-8")); cfg.pop("reference")
        L.PAPER.mkdir(parents=True, exist_ok=True); (L.PAPER / "strategy.json").write_text(json.dumps(cfg))

    def read(self, f, *a, **k):
        f = Path(f)
        if R / "states" not in f.parents or a or k:
            return self.read0(f, *a, **k)
        if f not in self.mem:
            self.mem[f] = self.read0(f)
        return self.mem[f]

    def set(self, now):
        NOW[0] = now
        i = max(j for j, t in enumerate(self.ready) if t <= now); f = max(j for j in range(i + 1) if self.kind[j] == "full")
        if self.state != (i, f):
            self.mem = {k: v for k, v in self.mem.items() if k.parent.name == self.names[f] and k.name == "bavg_features.parquet"}
            self.state = (i, f)
            L.PROC = extra_features.PROC = R / "states" / self.names[i]; bmodel.PROC = R / "states" / self.names[f]
            bmodel.training_features = lambda: pd.read_parquet(bmodel.PROC / "bavg_features.parquet")
            (self.box / "data/leaguepedia/bridge_maps.json").write_bytes((L.PROC / "bridge_maps.json").read_bytes())
        q = now.floor("30min"); s = self.sched  # the schedule is refreshed twice an hour
        s = s[(s["start"] >= q.floor("D") - pd.Timedelta(days=10)) & (s["start"] < q.floor("D") + pd.Timedelta(days=4))].copy()
        s.loc[s["known"] > q, ["Winner", "Team1Score", "Team2Score"]] = None
        s.drop(columns="known").to_parquet(self.box / "data/leaguepedia/schedule_recent.parquet", index=False)
        (self.box / "data/leaguepedia/schedule_recent.json").write_text(json.dumps({"refreshed": q.isoformat()}))


def names_once(world):
    sim0, mem = L.sim, {}

    def sim(a, b):
        k = (world.state[0], a, b)
        if k not in mem:
            if len(mem) > 3_000_000:
                mem.clear()
            mem[k] = sim0(a, b)
        return mem[k]
    L.sim = sim


def shortcut(world):
    real, store, fit = L.model_probs, {}, {}
    train0 = bmodel.lgb.train

    def train(prm, ds, num_boost_round):  # the same training rows give the same model until the next full update
        k = bmodel.PROC
        if k not in fit:
            fit.clear(); fit[k] = train0(prm, ds, num_boost_round=num_boost_round)
        return fit[k]
    bmodel.lgb.train = train

    def model_probs(model, mk, mu, now, games, tg, pg):
        day = int((world.rc["date"] <= now - pd.Timedelta(hours=24)).sum())
        key = lambda r: (world.state, day, r.team_a, r.team_b, pd.Timestamp(r.start), r.best_of, r.league, r.playoffs)
        ks = [key(r) for r in mu.itertuples(index=False)]
        new = mu[[k not in store for k in ks]]
        if len(new):
            for k in [k for k in store if k[0] != world.state]:
                del store[k]
            _, info, _ = real(model, mk.iloc[:0], new, now, games, tg, pg)
            for r, d in zip(new.itertuples(index=False), info):
                store[key(r)] = d
        info = [{**store[k], "ts": now.isoformat(timespec="seconds")} for k in ks]
        pa = {(d["team_a"], d["team_b"]): np.nan if d["p_series_a"] is None else d["p_series_a"] for d in info}
        return [pa.get((a, b), 1 - pa.get((b, a), np.nan)) for a, b in zip(mk["team_key"], mk["opp_key"])], info, {}
    return real, model_probs


def tick():
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        r = L.picks(.5, 48, 100.0, log=False)
    bad = [x for x in o.getvalue().splitlines() if x.startswith(("PROBLEM", "input alarm", "WARNING"))]
    return (r if len(r) else pd.DataFrame()), bad


def main():
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    what = sys.argv[1]
    (R / "rows").mkdir(exist_ok=True)
    W, V = World(), Venues(); L._get = V.get
    real, quick = shortcut(W)
    if what == "run":
        i, n = map(int, sys.argv[2].split("/")); part = np.array_split(np.arange(len(TICKS)), n)[i]
        if len(sys.argv) > 3:
            part = part[:int(sys.argv[3])]
        names_once(W); L.model_probs = quick; out, t0 = [], time.time()
        for k in part:
            W.set(TICKS[k]); r, bad = tick()
            out.append(r.drop(columns="won", errors="ignore"))
            if bad:
                print(f"{TICKS[k]:%m-%d %H:%M}", " || ".join(bad)[:400], flush=True)
            if k % 24 == 0:
                print(f"{TICKS[k]:%m-%d %H:%M} {W.names[W.state[0]]} rows {len(r)} picks {int(r['pick'].sum()) if len(r) else 0} {time.time() - t0:.0f}s", flush=True)
        pd.concat(out, ignore_index=True).to_parquet(R / "rows" / f"part{i}.parquet", index=False)
        print("done", f"{time.time() - t0:.0f}s")
    elif what == "log":
        for f in (R / "paper").glob("*.jsonl"):
            f.unlink()
        D = pd.concat([pd.read_parquet(f) for f in sorted((R / "rows").glob("part*.parquet"))]).sort_values("ts", kind="stable")
        for ts, r in D.groupby("ts", sort=False):
            NOW[0] = pd.Timestamp(ts)
            if r["pick"].any() or r["shadow"].any():
                with contextlib.redirect_stdout(io.StringIO()):
                    L.log_track(r.reset_index(drop=True), "")
        print(D["ts"].nunique(), "runs,", len(L.read_jsonl(R / "paper/picks.jsonl")), "picks,", len(L.read_jsonl(R / "paper/shadow_picks.jsonl")), "shadow picks")
    elif what == "exact":
        i, n = map(int, sys.argv[2].split("/")); ks = np.sort(np.random.default_rng(5).choice(len(TICKS), 12, replace=False))[i::n]
        L.model_probs = real; bmodel.lgb.train = type(bmodel.lgb).__dict__.get("x") or __import__("lightgbm").engine.train
        D = pd.concat([pd.read_parquet(f) for f in sorted((R / "rows").glob("part*.parquet"))])
        for k in ks:
            W.set(TICKS[k]); r, _ = tick()
            a = D[D["ts"] == TICKS[k].isoformat(timespec="seconds")].reset_index(drop=True)
            c = ["venue", "market", "team", "pick", "p_model", "edge", "cost", "stale_team", "busy_team", "unconfirmed"]
            same = len(a) == len(r) and all((a[x].fillna(-9) == r[x].fillna(-9)).all() for x in c)
            print(f"{TICKS[k]:%m-%d %H:%M} rows {len(r)} identical: {same}", "" if same else f"largest difference {np.abs(a['p_model'] - r['p_model']).max() if len(a) == len(r) else 'rows'}", flush=True)


if __name__ == "__main__":
    main()
