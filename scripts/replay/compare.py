"""Week replay, step 4: live picks against the backtest's bets, one by one: match, side, time, price, and why they differ. Picks only, no results.

    python scripts/replay/compare.py [first day] [day after the last]     -> data/replay/compare.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "data/replay"
a, z = (pd.Timestamp(x, tz="UTC") for x in (sys.argv[1:3] or ["2026-08-03", "2026-08-10"]))
tr = pd.read_parquet(R / "trace.parquet"); tr["t"] = tr["t"].astype("datetime64[ns, UTC]")
bt = pd.read_parquet(ROOT / "data/search/gates/h35_minor_b.parquet", columns=["series_id", "venue", "league", "T", "market", "side", "sig_ask", "cost", "t"]).rename(columns={"series_id": "sid"})
bt = bt[(bt["T"] >= a) & (bt["T"] < z)]; bt["t"] = bt["t"].astype("datetime64[ns, UTC]")
rows = pd.concat([pd.read_parquet(f) for f in sorted((R / "rows").glob("part*.parquet"))], ignore_index=True)
rows["ts"], rows["start"] = (pd.to_datetime(rows[c], utc=True).astype("datetime64[ns, UTC]") for c in ("ts", "start"))
rows["side"] = np.where(rows["outcome_index"] == 0, "yes", "no")
pk = pd.DataFrame([json.loads(x) for x in open(R / "paper/picks.jsonl", encoding="utf-8")])
pk["ts"], pk["start"] = (pd.to_datetime(pk[c], utc=True).astype("datetime64[ns, UTC]") for c in ("ts", "start")); pk["side"] = np.where(pk["outcome_index"] == 0, "yes", "no")
info = tr.drop_duplicates("market").set_index("market")[["sid", "T"]]
pk["sid"], pk["T"] = pk["market"].map(info["sid"]).fillna(pk["event"].fillna(pk["market"])), pk["market"].map(info["T"])
pk = pk[pk["T"].fillna(pk["start"]).between(a, z, inclusive="left")]
R0, TR = {k: d.sort_values("ts") for k, d in rows.groupby(["market", "side"])}, {k: d.sort_values("t") for k, d in tr.groupby(["market", "side"])}
FLAGS = ["opener", "reg_bo5", "busy_team", "stale_team", "unconfirmed", "bo2", "bo_unknown", "started", "input_alarm", "guard_failed", "major"]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda x: 1 / (1 + np.exp(-x))
W = {k: (v["w_market"], v["w_model"]) for k, v in json.loads((ROOT / "data/paper/strategy.json").read_text())["venues"].items()}


def near(d, col, t, limit="15min"):
    if d is None:
        return None
    i = d[col].searchsorted(t, side="right") - 1
    return None if i < 0 or t - d[col].iloc[i] > pd.Timedelta(limit) else d.iloc[i]


def swap(l, b, v):
    """Which difference turns the live edge into the backtest's (or back): blend weights, model chance, price."""
    e = lambda mid, pm, cost, w: sig(w[0] * lg(mid) + w[1] * lg(pm)) - cost
    w, bw = W[v], (b["w_market"], b["w_model"])
    L0, B0 = (l["market_mid"], l["yes_cost"]), (b["mid"], b["cost"])
    base = e(L0[0], l["p_model"], L0[1], w)
    return {"weights": e(L0[0], l["p_model"], L0[1], bw) - base, "model": e(L0[0], b["p_model"], L0[1], w) - base, "price": e(B0[0], l["p_model"], B0[1], w) - base}


# The backtest drops a whole series when its first signal has no quote two minutes later.
_s = tr[~tr["played_before"] & (tr["edge"] >= .06) & tr["cost"].between(.02, .98)].sort_values("t", kind="stable").drop_duplicates(["sid", "venue"])
SKIP = {(x.sid, x.venue): x.t for x in _s[_s["ask_2m"].isna()].itertuples()}


def why(first, m, side, t, v):
    """first: 'live' or 'backtest' picked at t; why hadn't the other?"""
    l, b = near(R0.get((m, side)), "ts", t + pd.Timedelta(minutes=0 if first == "live" else 4)), near(TR.get((m, side)), "t", t)
    if first == "backtest":
        if l is None:
            return "live: market not listed, one-sided or outside 0.5-48 h of its listed start", l, b
        f = [x for x in FLAGS if l[x]]
        if f:
            return "live guard: " + ", ".join(f), l, b
    elif b is None:
        return "backtest: " + ("match not in its data" if (m, side) not in TR else "outside its 48 h - 30 min before the real start"), l, b
    elif (b["sid"], v) in SKIP:
        return f"backtest: dropped the match, no quote 2 minutes after its first signal ({SKIP[b['sid'], v]:%d %H:%M})", l, b
    elif b["played_before"]:
        return "backtest: a team still had another match first (by real times)", l, b
    elif np.isnan(b["ask"]) or np.isnan(b["ask_2m"]):
        return "backtest: no quote younger than 10 minutes", l, b
    elif not b["has_pred"] or np.isnan(b["p_model"]):
        return "backtest: no prediction", l, b
    if l is None or b is None:
        return "?", l, b
    s = swap(l, b, v); d = 1 if first == "backtest" else -1
    k = max(s, key=lambda x: d * s[x])
    return f"edge {l['edge']:.3f} live / {b['edge']:.3f} backtest, mostly {k} ({', '.join(f'{x} {y:+.3f}' for x, y in s.items())})", l, b


out = []
for key, g in pd.concat([bt.assign(src="b"), pk.assign(src="l", t=pk["ts"], sig_ask=pk["yes_cost"])]).groupby(["sid", "venue"]):
    B, Lv = g[g["src"] == "b"], g[g["src"] == "l"]
    b, l = (B.iloc[0] if len(B) else None), (Lv.iloc[0] if len(Lv) else None)
    x = b if b is not None else l
    n = R0.get((x["market"], x["side"]));
    r = dict(sid=key[0], venue=key[1], league=x["league"], match=("" if n is None else f"{n['team'].iloc[0]} v {n['vs'].iloc[0]}"), T=x["T"], kind="both" if b is not None and l is not None else "only backtest" if l is None else "only live")
    if b is not None:
        r.update(b_market=b["market"], b_side=b["side"], b_t=b["t"], b_ask=b["sig_ask"], b_cost=b["cost"])
    if l is not None:
        r.update(l_market=l["market"], l_side=l["side"], l_t=l["ts"], l_ask=l["ask"] if l["side"] == "yes" else 1 - l["bid"], l_cost=l["cost"], l_route=l["route"])
    if r["kind"] == "both":
        r["same_side"] = l["team_key"] == n["team_key"].iloc[0] if n is not None else None
        r["dt_min"] = (l["ts"] - b["t"]).total_seconds() / 60
        if abs(r["dt_min"]) > 10 or not r["same_side"]:
            fst = ("backtest", b) if r["dt_min"] > 0 else ("live", l)
            r["why"], *_ = why(fst[0], fst[1]["market"], fst[1]["side"], fst[1]["t"], key[1])
        else:
            r["why"] = "same"
    else:
        fst = ("backtest", b) if l is None else ("live", l)
        r["why"], *_ = why(fst[0], fst[1]["market"], fst[1]["side"], fst[1]["t"], key[1])
    out.append(r)
d = pd.DataFrame(out).sort_values(["kind", "T"]); d.to_csv(R / "compare.csv", index=False)
print(d["kind"].value_counts().to_dict(), "| both: same side", int(d["same_side"].eq(True).sum()), "| within 10 min", int((d["dt_min"].abs() <= 10).sum()))
m = d[d["why"].eq("same")]; print("same time: price differs by more than 0.1c:", int(((m["l_ask"] - m["b_ask"]).abs() > .001).sum()), "of", len(m))
print(d["why"].str.replace(r"edge .*mostly (\w+).*", r"edge: \1", regex=True).str.replace(r" \(.*", "", regex=True).value_counts().to_string())
f = lambda t: "" if pd.isna(t) else f"{t:%d %H:%M}"
for r in d[d["why"] != "same"].itertuples():
    print(f"{r.kind:13s} {r.venue:6s} {r.league:5s} {r.match[:38]:38s} T {f(r.T)} | b {f(getattr(r, 'b_t', None))} {getattr(r, 'b_ask', float('nan')):.2f} | l {f(getattr(r, 'l_t', None))} {getattr(r, 'l_ask', float('nan')):.2f} | {r.why}")

m = d[d["kind"] == "both"]
print("both, all: live minus backtest, minutes: median", m["dt_min"].median(), "| entry cost (live at the signal, backtest 2 minutes later + 1c): median difference", round((m["l_cost"] - m["b_cost"]).median(), 4), "| quoted ask", round((m["l_ask"] - m["b_ask"]).median(), 4))
q = m[m["why"].eq("same")]; print("same time: ask difference, all", sorted(((q["l_ask"] - q["b_ask"]) * 100).round(1).tolist()), "| cost", round((q["l_cost"] - q["b_cost"]).median(), 4), "| cheaper route used", int((m["l_route"] != "direct").sum()))
print("weights, live", {k: [round(x, 2) for x in v] for k, v in W.items()}, "| backtest in August", tr.groupby("venue")[["w_market", "w_model"]].median().round(2).to_dict("index"))
j = rows.merge(tr, left_on=["market", "side"], right_on=["market", "side"], suffixes=("", "_b")); j = j[(j["ts"] - j["t"]).between(pd.Timedelta(0), pd.Timedelta("9min"))]
e = (j["p_model"] - j["p_model_b"]).abs().dropna(); print("model chance, live against backtest, same moment:", len(e), "rows, median", round(e.median(), 4), "90%", round(e.quantile(.9), 4), "max", round(e.max(), 3))
