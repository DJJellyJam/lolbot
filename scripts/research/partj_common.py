"""Shared parts of the part J tests: conservative entry-timing mechanics (H27/H35)."""
import numpy as np, pandas as pd
from lolbot.backtest import (_fit_blend, _last_game_before_series, _logit, _roi, _roi_ci, build_rows,
                             kalshi_fee, load_model)
from lolbot.evaluate import MAJOR_LEAGUES

W0, W1 = pd.Timestamp("2026-07-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")
MIN = 60 * 10**9
sig = lambda z: 1 / (1 + np.exp(-z))


def live_preds():
    """Honest backtest predictions, Jul+ replaced by live-code ones made from day-old data."""
    m = load_model("trprroster")
    alt = pd.read_parquet("data/processed/live_replay_preds.parquet").drop_duplicates("series_id").set_index("series_id")
    j = m.series_id.isin(alt.index)
    al = alt.reindex(m.series_id[j])
    same = al.team_a.to_numpy() == m.loc[j, "team_a"].to_numpy()
    m.loc[j, "p_series_a"] = np.where(same, al.p_series_a.to_numpy(), 1 - al.p_series_a.to_numpy())
    return m[~((m.start >= W0) & ~j)]


def month_coefs(g):
    out = {}
    for mo in sorted(g.month.unique()):
        h = g[g.month < mo]
        if h.series_id.nunique() >= 150:
            out[mo] = _fit_blend(h).coef_[0]
    return out


def ns(s):
    return pd.DatetimeIndex(s).as_unit("ns").asi8


class Book:
    """Arrays of one market's minute rows; at(t) gives the values standing at t (<= maxage min old)."""
    def __init__(self, df, cols):
        df = df.sort_values("ts")
        self.t, self.v = ns(df.ts), df[cols].to_numpy(float)

    def at(self, t, maxage=10):
        t = np.asarray(t, dtype="int64")
        i = np.searchsorted(self.t, t, side="right") - 1
        out = np.full((len(t), self.v.shape[1]), np.nan)
        ok = i >= 0
        ok[ok] = (t[ok] - self.t[i[ok]]) <= maxage * MIN
        out[ok] = self.v[i[ok]]
        return out


def grid(T, last, start_h=48):
    t = pd.date_range((T - pd.Timedelta(hours=start_h)).ceil("10min"), T - pd.Timedelta(minutes=30), freq="10min")
    return t[t > last] if pd.notna(last) else t


def show(name, x):
    if not len(x):
        print(f"  {name:34s}    0 bets"); return
    lo, hi = _roi_ci(x)
    c = f"  CLV mid {100 * (x.close_mid - x.cost).mean():+.1f}c" if "close_mid" in x else ""
    print(f"  {name:34s} {len(x):4d} bets  ROI {_roi(x):+6.1%} [{lo:+.1%}, {hi:+.1%}]  units {(x.won - x.cost).sum():+6.2f}"
          f"  won {x.won.mean():.3f} vs p {x.p.mean():.3f}{c}")


def guards(d):
    """Live guards: no openers (league's first 28 days of the year), no regular-season Bo5."""
    s = pd.read_parquet("data/processed/series.parquet").set_index("series_id")
    first = s[s.start.dt.year == 2026].groupby("league").start.min()
    r = s.loc[d.series_id]
    opener = (r.start - r.league.map(first)).to_numpy() < np.timedelta64(28, "D")
    return ~opener & ~((r.best_of == 5) & ~r.playoffs.astype(bool)).to_numpy()
