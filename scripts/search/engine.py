"""JOB 2 engine: one trial = settings -> ratings -> features -> walk-forward model -> calibrated series probabilities -> scores."""
import os
import sys
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lolbot.evaluate import MAJOR_LEAGUES, ece, series_prob  # noqa: E402
from lolbot.gbm import INTERNATIONAL                          # noqa: E402

PREP = Path(os.environ.get("LOLBOT_SEARCH_PREP", ROOT / "data" / "search" / "prep"))
POS = ["top", "jng", "mid", "bot", "sup"]
AWAY = INTERNATIONAL | {"EM", "AC", "CCWS", "DCGI", "WSCI", "ASI", "CT"}   # events, not a team's home league
WINDOWS = {"search": ("2021-07-01", "2022-01-01", "2024-01-01"),           # first prediction, scored from, scored to
           "confirm": ("2023-01-01", "2024-01-01", "2026-01-01"),
           "old": ("2024-01-01", "2024-01-01", "2026-01-01"),
           "fresh": ("2023-01-01", "2026-01-01", "2027-01-01")}  # part N, gate 2
TEST = bool(os.environ.get("LOLBOT_SEARCH_TEST"))  # code test: the "confirmation" is then a slice of the search years
if TEST:
    WINDOWS["confirm"] = ("2022-07-01", "2023-07-01", "2024-01-01")
BASE = dict(w=.8, k_player=35., k_team=50., blue_adv=30., reg_p=.4, reg_t=.4, off_p=200., off_t=100., new_mult=2., new_games=10,
            smooth_new=0, mov=0., k_league=0., hl_team=8, hl_player=10, model="lgb", trees=320, lr=.02, leaves=15, min_leaf=200,
            ff=.8, bf=.8, l2=5., l1=0., halflife=0., minor_w=1., start="2021-01-01", mono=1, seed=7, drop="")
ts = lambda s: pd.Timestamp(s, tz="UTC")


@lru_cache(None)
def data():
    g = pd.read_parquet(PREP / "games.parquet")
    names, code = {}, lambda x: -1 if not isinstance(x, str) else names.setdefault(x, len(names))
    lin = np.array([[[code(p) for p in row] for row in g[[f"{s}_{p}" for p in POS]].to_numpy()] for s in ("blue", "red")])
    pos = {x: i for i, x in enumerate(g["gameid"])}
    alt = {}
    for n in ("last", "roster"):
        a = np.full((2, len(g), 5), -1)
        d = pd.read_parquet(PREP / f"lineup_{n}.parquet")
        for gid, side, p, k in zip(d["gameid"], d["side"], d["position"], d["player_key"]):
            a[0 if side == "Blue" else 1, pos[gid], POS.index(p)] = code(k)
        alt[n] = a
    tn = {}
    team = np.array([[tn.setdefault(x, len(tn)) for x in g[f"{s}_key"]] for s in ("blue", "red")])
    s = pd.read_parquet(PREP / "series.parquet")
    f = g[g["first"]].assign(row=lambda d: d.index).set_index("series_id")
    s = s[s["series_id"].isin(f.index)].copy()
    s["row"] = f.loc[s["series_id"], "row"].to_numpy()
    s["flip"] = f.loc[s["series_id"], "blue_key"].to_numpy() != s["team_a"].to_numpy()
    s["minor"] = ~s["league"].isin(MAJOR_LEAGUES)
    s = s.sort_values("start").reset_index(drop=True)
    s["t"] = f.loc[s["series_id"], "date"].to_numpy()
    s["day"] = s["t"].dt.strftime("%Y-%m-%d")
    lg = pd.factorize(g["league"])
    return dict(g=g, lin=lin, alt=alt, team=team, s=s, nt=len(tn), np=len(names), lg=lg[0], away=np.array([x in AWAY for x in lg[1]]),
                day=(g["date"] - ts("1970-01-01")).dt.total_seconds().to_numpy() / 86400, minor=~g["league"].isin(MAJOR_LEAGUES).to_numpy())


class Pool:
    def __init__(s, n, off, reg, L, nl):
        s.r, s.n, s.y, s.off, s.reg, s.L = [0.] * n, [0] * n, [None] * n, off, reg, L
        s.home, s.snap, s.seen = [-1] * n, [0.] * n, [dict() for _ in range(nl)]

    def cur(s, e):
        h = s.home[e]
        return s.r[e] + (s.L[h] - s.snap[e] if h >= 0 else 0.)

    def mean(s, lg, now):
        d = s.seen[lg]
        if not d:
            return None
        c = now - 365
        v = [s.cur(e) for e, t in d.items() if t >= c]
        return sum(v) / len(v) if v else None

    def value(s, e, lg, now, yr):
        """Rating as of now, without changing anything."""
        if s.y[e] is None:
            m = s.mean(lg, now)
            return m - s.off if m is not None else 1400.
        r = s.cur(e)
        if s.y[e] != yr:
            m = s.mean(lg, now)
            if m is not None:
                r = m + (r - m) * (1 - s.reg)
        return r

    def get(s, e, lg, now, yr):
        if s.y[e] != yr:
            r = s.value(e, lg, now, yr)
            s.y[e] = yr
        else:
            r = s.cur(e)
        s.r[e] = r
        if s.home[e] >= 0:
            s.snap[e] = s.L[s.home[e]]
        return r


def ratings(c, alt="last", end=None):
    """Same model as lolbot.ratings.run_hybrid, plus margin of victory, league-strength moves and a smooth newcomer factor.
    -> rating gap with the actual lineups, and with the assumed lineups (first games of a series)."""
    D = data()
    g, lin, team, A = D["g"], D["lin"], D["team"], D["alt"][alt]
    n = len(g) if end is None else int((g["date"] < ts(end)).sum())
    nl = D["lg"].max() + 1
    L = [0.] * nl
    P, T = Pool(D["np"], c["off_p"], c["reg_p"], L, nl), Pool(D["nt"], c["off_t"], c["reg_t"], L, nl)
    act, al = np.empty(n), np.full(n, np.nan)
    lgs, day, yr = D["lg"].tolist(), D["day"].tolist(), g["date"].dt.year.tolist()
    y, first, mg = g["blue_win"].tolist(), g["first"].tolist(), g["margin"].fillna(7).tolist()
    lb, lr_, ab, ar, tb, tr = (x.tolist() for x in (lin[0], lin[1], A[0], A[1], team[0], team[1]))
    w, kp, kt, kl, mov, nm, ng, sm = c["w"], c["k_player"], c["k_team"], c["k_league"], c["mov"], c["new_mult"], c["new_games"], c["smooth_new"]
    away = D["away"].tolist()
    mult = [1 + (nm - 1) * (np.exp(-i / max(ng, 1)) if sm else i < ng) for i in range(400)] + [1.]
    for i in range(n):
        now, lg, yy = day[i], lgs[i], yr[i]
        rt = (T.get(tb[i], lg, now, yy), T.get(tr[i], lg, now, yy))
        ps = ([p for p in lb[i] if p >= 0], [p for p in lr_[i] if p >= 0])
        st = [w * sum([P.get(p, lg, now, yy) for p in q]) / len(q) + (1 - w) * r if q else r for q, r in zip(ps, rt)]
        act[i] = st[0] - st[1]
        if first[i]:
            qs = ([p for p in ab[i] if p >= 0], [p for p in ar[i] if p >= 0])
            al[i] = (lambda v: v[0] - v[1])([w * sum([P.value(p, lg, now, yy) for p in q]) / len(q) + (1 - w) * r if q else r for q, r in zip(qs, rt)])
        if y[i] != y[i]:
            continue
        e = y[i] - 1 / (1 + 10 ** (-(act[i] + c["blue_adv"]) / 400))
        if mov:
            e *= 1 - mov + mov * mg[i] / 7
        if kl:
            hb, hr = T.home[tb[i]], T.home[tr[i]]
            if hb >= 0 and hr >= 0 and hb != hr:
                L[hb] += kl * e
                L[hr] -= kl * e
        for sg, tm, q in ((1, tb[i], ps[0]), (-1, tr[i], ps[1])):
            for pool, k, es in ((T, kt, (tm,)), (P, kp, q)):
                for x in es:
                    pool.r[x] = pool.cur(x) + sg * k * e * mult[min(pool.n[x], 400)]
                    pool.n[x] += 1
                    if not away[lg] or pool.home[x] < 0:
                        pool.home[x] = lg if not away[lg] else -1
                    if pool.home[x] >= 0:
                        pool.snap[x] = L[pool.home[x]]
                    pool.seen[lg][x] = now
    return act, al


@lru_cache(8)
def block(kind, hl, which=""):
    return pd.read_parquet(PREP / (f"{kind}_{hl}{'_' + which if which else ''}.parquet"))


ORDER = [x.split("=")[1] for x in open(ROOT / "data/processed/trpr_model.txt", encoding="utf-8").read(4000).splitlines() if x.startswith("feature_names")][0].split()
GROUPS = {"rating": lambda f: f == "diff_rating", "team_early": lambda f: f in ("diff_gd10", "diff_gd15", "diff_xpd15", "diff_csd15", "diff_gd20"),
          "team_firsts": lambda f: f in ("diff_fb", "diff_fd", "diff_fh", "diff_ft", "diff_fbaron"),
          "team_objectives": lambda f: f in ("diff_drag_share", "diff_baron_share", "diff_tower_diff"),
          "team_pace": lambda f: f in ("diff_kpm", "diff_dpm_deaths", "diff_minutes"),
          "team_rates": lambda f: f in ("diff_vspm", "diff_wcpm", "diff_dmg_pm", "diff_gpm", "diff_cspm"), "team_winrate": lambda f: f == "diff_winrate",
          "activity": lambda f: f in ("diff_games", "diff_rest_days", "diff_games_30d"),
          "player_early": lambda f: f in ("diff_p_gd15", "diff_p_xpd15", "diff_p_csd15"),
          "player_stats": lambda f: f in ("diff_p_kda", "diff_p_kp", "diff_p_dmgshare", "diff_p_goldshare", "diff_p_vspm", "diff_p_dpm", "diff_p_cspm"),
          "player_winrate": lambda f: f == "diff_p_winrate", "experience": lambda f: f.startswith("diff_p_games") or f in ("diff_p_newcomers", "diff_p_overlap_prev"),
          "patch": lambda f: "patch" in f or "adapt" in f, "context": lambda f: f in ("playoffs", "game_num", "international")}


def frames(c, alt, end=None):
    """Training frame (actual lineups) and prediction frame (assumed lineup for first games)."""
    g = data()["g"]
    act, al = ratings(c, alt, end)
    n = len(act)
    tm, pa, pl = block("team", c["hl_team"]), block("player", c["hl_player"], "actual"), block("player", c["hl_player"], alt)
    cols = {}
    for f in ORDER:
        if f == "diff_rating":
            cols[f] = act, al
        elif f in ("playoffs", "game_num", "international"):
            v = g["game" if f == "game_num" else f].to_numpy(float)[:n]
            cols[f] = v, v
        elif f in tm:
            cols[f] = (tm[f].to_numpy()[:n],) * 2
        elif f in pa:
            cols[f] = pa[f].to_numpy()[:n], pl[f].to_numpy()[:n]
        else:
            cols[f] = (g[f].to_numpy(float)[:n],) * 2
    dropped = [x for x in c["drop"].split("+") if x]
    keep = [f for f in ORDER if not any(GROUPS[x](f) for x in dropped)]
    X, Xa = (np.column_stack([cols[f][j] for f in keep]) for j in (0, 1))
    return X, Xa, keep, np.array([f.startswith("diff_") for f in keep])


def fit_predict(c, X, y, w, Xt, diff, keep):
    """-> side-neutral P(blue wins)"""
    sw = Xt.copy()
    sw[:, diff] *= -1
    m = c["model"]
    if m == "lgb":
        prm = dict(objective="binary", learning_rate=c["lr"], num_leaves=int(c["leaves"]), min_data_in_leaf=int(c["min_leaf"]), feature_fraction=c["ff"],
                   bagging_fraction=c["bf"], bagging_freq=1, lambda_l2=c["l2"], lambda_l1=c["l1"], verbose=-1, seed=int(c["seed"]), num_threads=1,
                   monotone_constraints=[1 if f == "diff_rating" and c["mono"] else 0 for f in keep])
        b = lgb.train(prm, lgb.Dataset(X, y, weight=w), num_boost_round=int(c["trees"]))
        p, q = b.predict(Xt, num_threads=1), b.predict(sw, num_threads=1)
    else:
        sd = np.nanstd(X, 0) + 1e-9
        mu = np.where(diff, 0, np.nanmean(X, 0))
        z = lambda A: np.clip(np.nan_to_num((A - mu) / sd), -6, 6)
        Z, Zt, Zs = z(X), z(Xt), z(sw)
        if m == "rating":
            i = [keep.index("diff_rating")]
            Z, Zt, Zs = Z[:, i], Zt[:, i], Zs[:, i]
        w = np.ones(len(y)) if w is None else w
        if m in ("logit", "rating"):
            from sklearn.linear_model import LogisticRegression
            b = LogisticRegression(C=c.get("C", 1.), max_iter=300).fit(Z, y, sample_weight=w)
        elif m == "et":
            from sklearn.ensemble import ExtraTreesClassifier
            b = ExtraTreesClassifier(int(c.get("et_n", 200)), min_samples_leaf=int(c.get("et_leaf", 60)), max_features=c.get("et_mf", .4), n_jobs=1,
                                     random_state=int(c["seed"])).fit(Z, y, sample_weight=w)
        else:  # small neural net, trained on both orientations
            from sklearn.neural_network import MLPClassifier
            i = np.random.default_rng(int(c["seed"])).choice(len(y), len(y), p=w / w.sum()) if np.ptp(w) else np.arange(len(y))
            F = np.where(diff, -1, 1)
            b = MLPClassifier((int(c.get("nn_h", 16)),), alpha=c.get("nn_a", 1.), learning_rate_init=.002, batch_size=512, max_iter=int(c.get("nn_it", 12)),
                              random_state=int(c["seed"])).fit(np.r_[Z[i], Z[i] * F], np.r_[y[i], 1 - y[i]])
        p, q = b.predict_proba(Zt)[:, 1], b.predict_proba(Zs)[:, 1]
    return .5 * (p + 1 - q)


def raw(c, window="search", step=1, alt=None, seeds=None):
    """Per-game P(team_a wins) for every series predicted walk-forward (retrained every `step` months)."""
    c = {**BASE, **c}
    D = data()
    p0, _, p1 = WINDOWS[window]
    X, Xa, keep, diff = frames(c, alt or ("last" if window == "search" else "roster"), p1)
    dt = D["g"]["date"].iloc[:len(X)]
    y = D["g"]["blue_win"].to_numpy(float)[:len(X)]
    first = D["g"]["first"].to_numpy()[:len(X)]
    base = (dt >= ts(c["start"])).to_numpy() & ~np.isnan(y)
    out = np.full(len(D["g"]), np.nan)
    ms = pd.date_range(ts(p0), ts(p1), freq=f"{step}MS")
    for a, b in zip(ms[:-1], ms[1:]):
        tr, te = base & (dt < a).to_numpy(), first & ((dt >= a) & (dt < b)).to_numpy()
        w = np.ones(tr.sum())
        if c["halflife"]:
            w *= .5 ** ((a - dt[tr]).dt.total_seconds().to_numpy() / 86400 / c["halflife"])
        if c["minor_w"] != 1:
            w *= np.where(D["minor"][:len(X)][tr], c["minor_w"], 1)
        w = None if np.ptp(w) == 0 else w / w.mean()
        ps = [fit_predict({**c, "seed": s}, X[tr], y[tr], w, Xa[te], diff, keep) for s in (seeds or [c["seed"]])]
        out[np.flatnonzero(te)] = 1 / (1 + np.exp(-np.mean([np.log(p / (1 - p)) for p in np.clip(ps, 1e-4, 1 - 1e-4)], 0)))
    s = D["s"]
    p = out[s["row"].to_numpy()]
    return np.where(s["flip"], 1 - p, p)


lg_ = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def slope(x, y, w=None):
    """Side-neutral Platt: P = sigmoid(b x), no intercept."""
    b = 1.
    for _ in range(25):
        p = 1 / (1 + np.exp(-b * x))
        d = (x * (y - p)).sum() / max((x * x * p * (1 - p)).sum(), 1e-9)
        b += d
        if abs(d) < 1e-9:
            break
    return b


def calibrate(pg, window="search", expanding=True):
    """Series probabilities; the slope per best-of comes only from series before each month ('old' setup: from 2024-25 itself)."""
    s = data()["s"]
    bo, y, t = s["best_of"].to_numpy(), s["a_win"].to_numpy(float), s["t"]
    x = lg_(series_prob(pg, bo))
    out, ok = np.full(len(s), np.nan), ~np.isnan(pg)
    _, a0, a1 = WINDOWS[window]
    ms = pd.date_range(ts(a0), ts(a1), freq="MS") if expanding else [ts(a0), ts(a1)]
    for a, b in zip(ms[:-1], ms[1:]):
        past, now = ok & (t < (a if expanding else b)).to_numpy(), ok & ((t >= a) & (t < b)).to_numpy()
        for n in (1, 3, 5):
            f = past & (bo == n)
            f = f if f.sum() >= 200 else past
            m = now & (bo == n)
            out[m] = 1 / (1 + np.exp(-slope(x[f], y[f]) * x[m]))
    return out


def loss(p):
    y = data()["s"]["a_win"].to_numpy(float)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def score(p):
    s = data()["s"]
    ok, mi = ~np.isnan(p), s["minor"].to_numpy()
    l, y = loss(p), s["a_win"].to_numpy(float)
    m = ok & mi
    return dict(n=int(ok.sum()), n_minor=int(m.sum()), minor=float(l[m].mean()), all=float(l[ok].mean()), major=float(l[ok & ~mi].mean()),
                ece=float(ece(y[ok], p[ok])), ece_minor=float(ece(y[m], p[m])))
