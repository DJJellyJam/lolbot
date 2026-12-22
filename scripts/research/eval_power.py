"""J2: how many bets / series / weeks each 2027 measure needs, from 2026 spreads. Diagnostic."""
from partj_common import *
from partj_common import _logit
from sklearn.linear_model import LogisticRegression

Z = 1.645 + 0.842  # one-sided 5% test, 80% power
need = lambda sd, eff: int(np.ceil((Z * sd / eff) ** 2))
R = build_rows(load_model("trprroster"), "2026-01-01", 6, 6, 0.11)
R = R[R.venue.isin(["kalshi", "polyus"]) & ~R.league.isin(MAJOR_LEAGUES)].sort_values("x_is_a", ascending=False).drop_duplicates(["series_id", "venue"])
sp = load_model("trprroster"); first = sp[sp.start.dt.year == 2026].groupby("league").start.min()
R["opener"] = (R.start - R.league.map(first)) < pd.Timedelta(days=28); R["mo"] = R.start.dt.month
W = {"kalshi": (0.710, 0.363), "polyus": (0.736, 0.328)}
print("minor series with a 6 h price, by month (all / after opener guard):")
for v, g in R.groupby("venue"):
    print(" ", v, g.groupby("mo").size().to_dict(), "/", g[~g.opener].groupby("mo").size().to_dict())
b = pd.read_parquet("data/processed/entry_check_h35.parquet"); b = b[b.rule == "timing"]
print("\nper-bet spreads (H35 conservative, Jul-Oct):")
for v, x in b.groupby("venue"):
    cm, cb = x.close_mid - x.cost, x.close_bid - x.cost; roi = (x.won - x.cost) / x.cost.mean()
    print(f"  {v}: CLV mid {100 * cm.mean():+.1f}c sd {100 * cm.std():.1f}; CLV bid {100 * cb.mean():+.1f}c sd {100 * cb.std():.1f}; ROI sd {roi.std():.2f}")
    print("    bets needed: CLV mid +3c %d, +2c %d, +1c %d | CLV bid +1c %d | ROI +20%% %d, +10%% %d, +5%% %d" % (
        need(cm.std(), .03), need(cm.std(), .02), need(cm.std(), .01), need(cb.std(), .01), need(roi.std(), .2), need(roi.std(), .1), need(roi.std(), .05)))
ll = lambda y, p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
print("\nper-series measures (6 h, minor):")
for v, x in R.groupby("venue"):
    y = x.won.to_numpy(float); m, o = np.clip(x.p_mkt, .01, .99).to_numpy(), np.clip(x.p_model, .01, .99).to_numpy()
    bl = np.clip(sig(W[v][0] * _logit(m) + W[v][1] * _logit(o)), .01, .99)
    d1, d2 = ll(y, m) - ll(y, o), ll(y, m) - ll(y, bl)
    X = np.c_[_logit(m), _logit(o)]; w = np.array(W[v]); q = sig(X @ w)
    se = np.sqrt(np.diag(np.linalg.inv((X * (q * (1 - q))[:, None]).T @ X)))
    q1 = sig(_logit(o)); s1 = np.sqrt(1 / np.sum(q1 * (1 - q1) * _logit(o) ** 2))
    n = len(x)
    print(f"  {v} n={n}: market-model log loss {d1.mean():+.4f} sd {d1.std():.3f}; market-blend {d2.mean():+.4f} sd {d2.std():.3f} (in-sample weights)")
    print(f"    series needed: model beats/loses by 0.01: {need(d1.std(), .01)}; blend better by 0.005: {need(d2.std(), .005)}; by 0.01: {need(d2.std(), .01)}")
    print(f"    horse-race model weight {w[1]}: SE {se[1]:.3f} at n={n}; series needed to show weight > 0: {int(np.ceil(n * (Z * se[1] / w[1]) ** 2))}; if true weight is 0.2: {int(np.ceil(n * (Z * se[1] / .2) ** 2))}")
    print(f"    calibration slope SE {s1:.3f} at n={n}; series for SE 0.10: {int(np.ceil(n * (s1 / .10) ** 2))}, 0.15: {int(np.ceil(n * (s1 / .15) ** 2))}")
