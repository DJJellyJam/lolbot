"""H42 two-read design: false-pass rate and power (part M, A4). Uses no 2027 data and tests nothing on 2026.

Whole match days of 2026's early Polymarket US bets are drawn with replacement (keeps the spread and the
same-day clustering), CLV is shifted so that the dollar-weighted true mean is the assumed value, and the
rule is applied: bootstrap by match day, interim at 40 picks, final at 100. Sizes are unknown (no 2026
order books), so three made-up size patterns are used:
  equal  every pick has $100 or more
  mixed  sizes unrelated to CLV: log-normal, median $70 (60% have $50 or more)
  thin   as mixed, but the best prices have the least money (rank correlation about -0.5)
  thinN  as thin, with median $N instead of $70: more money overall, so the size bar is met more often
"full" = both parts of the rule (price and size), which is what counts as a pass.

    python scripts/research/h42_power.py [sims] [sizes] [true CLVs]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

N1, N2, B = 40, 100, 1500


def load():
    d = pd.read_parquet("data/processed/early_listing_h35.parquet")
    d = d[~d.kalshi_live.astype(bool) & d.close_mid.notna()]
    day = pd.to_datetime(d["T"] if "T" in d else d["start"] if "start" in d else d["t"], utc=True).dt.date
    return (100 * (d.close_mid - d.cost)).to_numpy(), pd.factorize(day)[0]


def sizes(clv, how, rng):
    if how == "equal":
        return np.full(len(clv), 100.0)
    z = rng.standard_normal(len(clv))
    if how.startswith("thin"):
        r = (np.argsort(np.argsort(clv + rng.normal(0, 1e-6, len(clv)))) + .5) / len(clv)
        from scipy.stats import norm
        z = -0.52 * norm.ppf(r) + np.sqrt(1 - .52**2) * z
    return np.exp(np.log(float(how[4:] or 70) if how.startswith("thin") else 70) + 1.33 * z)


def lower(clv, w, day, qs, rng):
    """Lower CI ends of the dollar-weighted mean, bootstrapped over match days."""
    k = pd.factorize(day)[0]; n = k.max() + 1
    num, den = np.bincount(k, w * clv, n), np.bincount(k, w, n)
    c = rng.multinomial(n, np.full(n, 1 / n), B).astype(np.float32)
    return np.quantile((c @ num) / np.maximum(c @ den, 1e-9), qs)


def job(a):
    how, mu, sims, seed = a
    clv, day = load(); rng = np.random.default_rng(seed)
    byday = [np.flatnonzero(day == k) for k in range(day.max() + 1)]
    # the population's dollar-weighted mean under this size pattern
    ws = [np.minimum(sizes(clv, how, rng), 100) for _ in range(400)]
    m0 = np.mean([(w * clv).sum() / w.sum() for w in ws])
    out = []
    for _ in range(sims):
        ids, dd, n, j = [], [], 0, 0
        while n < N2:
            i = byday[rng.integers(len(byday))]; ids.append(i); dd.append(np.full(len(i), j)); n += len(i); j += 1
        i, dd = np.concatenate(ids)[:N2], np.concatenate(dd)[:N2]
        # sizes follow the bet's CLV rank in the population
        usd = sizes(clv, how, rng)[i]
        x, w = clv[i] - m0 + mu, np.minimum(usd, 100)
        a1 = lower(x[:N1], w[:N1], dd[:N1], [.005, .0025, .001], rng)
        a2 = lower(x, w, dd, [.05, .04, .03, .025], rng)
        out.append((*(a1 > 0), *(a2 > 0), (usd[:N1] >= 50).mean() >= .6, (usd >= 50).mean() >= .6))
    return how, mu, np.array(out, float)


if __name__ == "__main__":
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    HOW = (sys.argv[2] if len(sys.argv) > 2 else "equal,mixed,thin,thin150").split(",")
    MU = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,5,10,15").split(",")]
    clv, day = load()
    print(f"2026 early bets: {len(clv)} on {day.max() + 1} match days, CLV mean {clv.mean():.1f}c, sd {clv.std():.1f}c")
    parts = 2
    jobs = [(h, m, sims // parts, 1000 * i + 10 * j + s) for i, h in enumerate(HOW) for j, m in enumerate(MU) for s in range(parts)]
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for h, m, o in ex.map(job, jobs):
            res.setdefault((h, m), []).append(o)
    rows = []
    for (h, m), o in res.items():
        o = np.vstack(o); i99, i995, i998, f90, f92, f94, f95, s1, s2 = o.T; full = lambda i, f: np.maximum(i * s1, f * s2).mean()
        rows.append({"sizes": h, "true_clv": m, "price interim 99": i99.mean(), "price final 90": f90.mean(), "price either": np.maximum(i99, f90).mean(),
                     "size bar met": s2.mean(), "full interim": (i99 * s1).mean(), "full 99/90": full(i99, f90), "full 99.8/90": full(i998, f90),
                     "full 99/92": full(i99, f92), "full 99/94": full(i99, f94), "full 99.8/95": full(i998, f95)})
    print((pd.DataFrame(rows).set_index(["sizes", "true_clv"]) * 100).round(1).to_string())
