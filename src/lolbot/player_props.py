"""Kills, deaths and assists per player (side project, user 2026-12-24). Nothing in the match-winner bot imports this. No bets, no prices.

One map: the winner comes from the map chance; the winner's and the loser's kills are over-dispersed counts that share a pace factor; kills and
deaths are divided over the five players with shares that vary from map to map; every kill of a team-mate is assisted with a player's own chance.
A series: the series-shape model gives the map chance per draw, so team-mates, opponents and maps move together.

    m = Model.fit(rows, q, y)         rows: `history` tables, q: `features` of past matches, y: what happened
    s = simulate(m, q.iloc[i], n)     s[stat]: draws x maps x 10 players (blue five, then red five; -1 = map not played)
    total(s["kills"], maps, unplayed) counts over maps 1..maps
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

POS = ("top", "jng", "mid", "bot", "sup")
STATS = ("kills", "deaths", "assists")
HOUR = 3600 * 10**9
UNPLAYED = ("void", "played")  # void: no result unless every map of the bet was played; played: count the maps that were played


@dataclass(frozen=True)
class Setup:
    hl_player: float = 25   # half-life in games
    hl_team: float = 15
    hl_league: float = 40
    m_player: float = 60    # weight of the position's normal, in team kills
    m_team: float = 60      # ... of the league's normal, in kills
    m_opp: float = 120
    other: float = .7       # weight of games with the other outcome (wins for the loss rate and the reverse)
    opp_pos: float = .5     # exponent of what the opponent gives up to the position


def rows(pg: pd.DataFrame, gm: pd.DataFrame) -> pd.DataFrame:
    """One row per player and game, sorted by time: t, e (start, end in ns), league, team, opp, player, role, win, k, d, a, tk, td."""
    p = pg[pg["position"].isin(POS)]
    g = gm[["gameid", "gamelength", "blue_key", "red_key"]].drop_duplicates("gameid")
    p = p.merge(g.rename(columns={"gamelength": "len_s"}), on="gameid")
    t = pd.DatetimeIndex(p["date"]).as_unit("ns").asi8
    d = pd.DataFrame(dict(game=p["gameid"].to_numpy(), t=t, e=t + (p["len_s"].fillna(2000).to_numpy() * 1e9).astype("int64"), league=p["league"].astype(str).to_numpy(), blue=(p["side"] == "Blue").to_numpy(),
                          team=p["team_key"].to_numpy(), player=p["player_key"].to_numpy(), role=p["position"].map(POS.index).to_numpy(), win=p["result"].astype(int).to_numpy(),
                          k=p["kills"].to_numpy(float), d=p["deaths"].to_numpy(float), a=p["assists"].to_numpy(float)))
    d["opp"] = np.where(d["blue"], p["red_key"], p["blue_key"])
    d = d.dropna(subset=["k", "d", "a"])
    n = d.groupby(["game", "blue"])["k"].transform("size")
    d = d[(n == 5)]
    d["tk"] = d.groupby(["game", "blue"])["k"].transform("sum")
    d["td"] = d.groupby(["game", "blue"])["d"].transform("sum")
    n = d.groupby("game")["k"].transform("size")
    return d[n == 10].sort_values(["t", "game", "blue", "role"], ascending=[True, True, False, True], kind="stable").reset_index(drop=True)


def norms(d: pd.DataFrame) -> dict:
    """[win][role]: share of kills, share of deaths, assists per kill of a team-mate."""
    g = d.groupby(["win", "role"])[["k", "d", "a", "tk", "td"]].sum()
    f = lambda x: x.to_numpy().reshape(2, 5)
    return dict(k=f(g["k"] / g["tk"]), d=f(g["d"] / g["td"]), a=f(g["a"] / (g["tk"] - g["k"])), exe=float(1 - (d["tk"].sum() / d["td"].sum())))


def _sums(key, t, e, x: np.ndarray, hl: float):
    """Exponentially fading sums of the columns of x per key, after each game: {key: (end times, sums)}."""
    lam = .5 ** (1 / hl)
    o = {}
    for k, i in pd.Series(np.arange(len(key))).groupby(np.asarray(key), sort=False).indices.items():
        v = np.empty((len(i), x.shape[1]))
        s = np.zeros(x.shape[1])
        for n, j in enumerate(i):
            s = s * lam + x[j]
            v[n] = s
        o[k] = (np.maximum.accumulate(e[i]), v)
    return o


class History:
    """Everything a prediction needs, readable at any moment without later games."""

    def __init__(self, d: pd.DataFrame, nm: dict, s: Setup):
        self.nm, self.s = nm, s
        t, e, w, r = (d[c].to_numpy() for c in ("t", "e", "win", "role"))
        two = lambda x: np.column_stack([x * (w == 0), x * (w == 1)])
        ek, ed, ea = d["tk"].to_numpy() * nm["k"][w, r], d["td"].to_numpy() * nm["d"][w, r], (d["tk"] - d["k"]).to_numpy() * nm["a"][w, r]
        p = np.column_stack([two(x) for x in (d["k"].to_numpy(), ek, d["d"].to_numpy(), ed, d["a"].to_numpy(), ea)])
        self.player = _sums(d["player"].to_numpy(), t, e, p, s.hl_player)
        self.given = _sums(np.char.add(np.char.add(d["opp"].to_numpy(str), "|"), r.astype(str)), t, e, p, s.hl_team)
        x = d.drop_duplicates(["game", "blue"])
        t, e, w = (x[c].to_numpy() for c in ("t", "e", "win"))
        two = lambda v: np.column_stack([v * (w == 0), v * (w == 1)])
        tk = x["tk"].to_numpy()
        self.world = _sums(np.zeros(len(x), int), t, e, np.column_stack([two(tk), two(np.ones(len(x)))]), 1500)
        self.league = _sums(x["league"].to_numpy(), t, e, np.column_stack([two(tk), two(np.ones(len(x)))]), s.hl_league)
        # the level each game had to be measured against: the league's just before it
        lv = np.array([self.level(l, a)[b] for l, a, b in zip(x["league"], x["t"], w)])
        self.team = _sums(x["team"].to_numpy(), t, e, np.column_stack([two(tk), two(lv)]), s.hl_team)
        self.allow = _sums(x["opp"].to_numpy(), t, e, np.column_stack([two(tk), two(lv)]), s.hl_team)

    @staticmethod
    def _at(store, k, u):
        z = store.get(k)
        if z is None:
            return None
        i = np.searchsorted(z[0], u, side="right")
        return z[1][i - 1] if i else None

    def level(self, league, u):
        """[loser's, winner's] kills in the league now."""
        a, b = self._at(self.world, 0, u), self._at(self.league, league, u)
        w = (a[:2] + 11.) / (a[2:] + 1.) if a is not None else np.array([8., 18.])
        return w if b is None else (b[:2] + 20 * w) / (b[2:] + 20)

    def _ratio(self, v, i, m):
        """[loss, win] ratio of happened to expected, columns i.. (2 happened, 2 expected)."""
        if v is None:
            return np.ones(2)
        o, h, x = self.s.other, v[i:i + 2], v[i + 2:i + 4]
        return (h + o * h[::-1] + m) / (x + o * x[::-1] + m)

    def query(self, u: int, league: str, teams, lineups) -> dict:
        s, lv = self.s, self.level(league, u)
        q = dict(level=lv, team=np.array([self._ratio(self._at(self.team, t, u), 0, s.m_team) for t in teams]),
                 allow=np.array([self._ratio(self._at(self.allow, t, u), 0, s.m_team) for t in teams[::-1]]))  # allow[i]: given up by the opponent of i
        sh = {x: np.empty((2, 2, 5)) for x in "kda"}  # side, outcome, role
        for i in (0, 1):
            for r in range(5):
                v = self._at(self.player, lineups[i][r], u) if lineups[i][r] is not None else None
                g = self._at(self.given, f"{teams[1 - i]}|{r}", u)
                for c, x in enumerate("kda"):
                    pos = self._ratio(g, 4 * c, s.m_opp)
                    sh[x][i, :, r] = self.nm[x][:, r] * self._ratio(v, 4 * c, s.m_player) * pos ** s.opp_pos
        for x in "kd":
            sh[x] /= sh[x].sum(2, keepdims=True)
        sh["a"] = np.clip(sh["a"], .02, .95)
        return {**q, **{f"s{x}": v for x, v in sh.items()}}


def features(h: History, m: pd.DataFrame) -> dict:
    """m: u (ns, latest game end that may be known), league, blue, red (team keys), lineups ([blue five], [red five]), p (blue wins a map), best_of."""
    z = [h.query(u, l, (b, r), x) for u, l, b, r, x in zip(m["u"], m["league"], m["blue"], m["red"], m["lineups"])]
    q = {k: np.stack([x[k] for x in z]) for k in z[0]}
    return {**q, "p": m["p"].to_numpy(float), "best_of": m["best_of"].to_numpy(int)}


def design(q: dict, win: int):
    """Inputs of the kill count of each side if that side wins (win=1) or loses (win=0): [n, 2 sides, columns]."""
    p = np.clip(np.column_stack([q["p"], 1 - q["p"]]), .02, .98)
    return np.stack([np.ones_like(p), np.log(q["level"][:, [win, win]]), np.log(q["team"][:, :, win]), np.log(q["allow"][:, :, win]), np.log(p / (1 - p))], 2)


@dataclass
class Model:
    beta: np.ndarray            # [loss, win] x design columns
    pace: np.ndarray            # [loss, win] strength of the pace factor both teams share (sd of its log)
    own: np.ndarray             # [loss, win] sd of each team's own log factor
    conc_k: float               # Dirichlet weight of the kill shares
    even_d: float               # deaths are spread more evenly than by chance: share of the "one death each" rounds that happen
    conc_a: np.ndarray          # per position
    exe: float                  # deaths without a killer, per death
    shape: dict = field(default_factory=dict)  # best_of -> (a, log kappa) of the series shape
    form: float = .10           # sd of the log factor a player keeps through a series

    @classmethod
    def fit(cls, q: dict, y: dict, shape: dict | None = None, exe: float = .01) -> "Model":
        """y: win (blue won map 1), k, d, a [n, 2, 5]."""
        from scipy.optimize import minimize, minimize_scalar
        from scipy.special import betaln, gammaln
        n = len(y["win"])
        side = np.column_stack([y["win"] == 1, y["win"] == 0]).astype(int)      # outcome per side
        tk = y["k"].sum(2)
        X = np.where(side[:, :, None] == 1, design(q, 1), design(q, 0))
        beta, mu = np.zeros((2, X.shape[2])), np.empty((n, 2))
        for w in (0, 1):
            x, k = X[side == w], tk[side == w]
            f = lambda b: (np.exp(x @ b) - k * (x @ b)).mean() + 2e-3 * ((b[2:] - 0) ** 2).sum()
            g = lambda b: x.T @ (np.exp(x @ b) - k) / len(k) + np.r_[0, 0, 4e-3 * b[2:]]
            beta[w] = minimize(f, np.r_[0, 1, np.zeros(X.shape[2] - 2)], jac=g, method="BFGS").x
            mu[side == w] = np.exp(x @ beta[w])
        # spread from the moments: E[(k-mu)^2 - k] = mu^2 (exp(s^2) - 1), E of the product of both teams' = mu mu (exp(pace^2) - 1)
        r = tk - mu
        both = max((r[:, 0] * r[:, 1]).sum() / (mu[:, 0] * mu[:, 1]).sum(), 1e-4)
        tot = [max(((r ** 2 - tk)[side == w]).sum() / (mu ** 2)[side == w].sum(), 1e-4) for w in (0, 1)]
        both, tot = np.log1p(both), [np.log1p(v) for v in tot]                 # covariance and variances of the two log factors
        a = np.clip(both * np.sqrt(tot[1] / tot[0]) / np.sqrt(both), 0, None) if both < np.sqrt(tot[0] * tot[1]) else tot[1] / np.sqrt(tot[1])
        a = min(max(a, both / np.sqrt(tot[0])), np.sqrt(tot[1]))               # the winner's strength; the loser's gives the covariance
        pace = np.array([min(both / a, np.sqrt(tot[0])), a])
        own = np.sqrt(np.maximum(np.array(tot) - pace ** 2, 1e-6))
        pick = lambda s: np.take_along_axis(s, side[:, :, None, None], 2)[:, :, 0]

        def conc(c, s):
            t, s = c.reshape(-1, 5), np.clip(s.reshape(-1, 5), 1e-4, 1)
            f = lambda lk: -np.mean(gammaln(np.exp(lk)) - gammaln(np.exp(lk) + t.sum(1)) + (gammaln(t + np.exp(lk) * s) - gammaln(np.exp(lk) * s)).sum(1))
            return float(np.exp(minimize_scalar(f, bounds=(1, 9), method="bounded").x))

        td, sd = y["d"].sum(2), pick(q["sd"])
        even = 1 - ((y["d"] - td[..., None] * sd) ** 2).sum() / (td[..., None] * sd * (1 - sd)).sum()
        even = float(np.clip(even, 0, .9))
        ca = []
        sa = pick(q["sa"])
        for i in range(5):
            m, a, s = (tk - y["k"][:, :, i]).ravel(), y["a"][:, :, i].ravel(), sa[:, :, i].ravel()
            ok = a <= m
            f = lambda lk: -np.mean((betaln(a + np.exp(lk) * s, m - a + np.exp(lk) * (1 - s)) - betaln(np.exp(lk) * s, np.exp(lk) * (1 - s)))[ok])
            ca.append(float(np.exp(minimize_scalar(f, bounds=(1, 9), method="bounded").x)))
        return cls(beta, pace, own, conc(y["k"], pick(q["sk"])), even, np.array(ca), exe, shape or {})


def team_kills(m: Model, q: dict) -> np.ndarray:
    """Expected kills [match, side, outcome]; times the level correction if `with_level` added one."""
    mu = np.stack([np.exp(design(q, w) @ m.beta[w]) for w in (0, 1)], 2)
    return mu * q["lift"][:, None, None] if "lift" in q else mu


@dataclass(frozen=True)
class Level:
    """Running correction for the recent level of kills (deaths follow, they are the other side's kills) and of assists per kill: what happened over
    what the model expected GIVEN the winner, so no win chance is needed. Shown next to the uncorrected model, never instead of it."""
    hl: float = 150       # half-life in games, all leagues together (set on 2022-23)
    m: float = 4000       # weight of "no correction", in kills


def level_history(m: Model, h: History, d: pd.DataFrame, since: int) -> tuple[np.ndarray, np.ndarray]:
    """Per game started after `since` (ns): end time and [kills, expected kills, assists, expected assists]. d: `rows`."""
    x = d[d["t"] >= since]
    c = {k: x[k].to_numpy().reshape(-1, 2, 5) for k in ("t", "e", "win", "k", "a", "player", "team", "league")}
    n = len(c["t"])
    q = features(h, pd.DataFrame(dict(u=c["t"][:, 0, 0] - HOUR, league=c["league"][:, 0, 0], blue=c["team"][:, 0, 0], red=c["team"][:, 1, 0], lineups=list(c["player"]), p=.5, best_of=1)))
    o = c["win"][:, :, 0]
    i, s = np.arange(n)[:, None], np.array([[0, 1]])
    mu, sa = team_kills(m, q)[i, s, o], q["sa"][i, s, o]
    tk = c["k"].sum(2)
    v = np.column_stack([tk.sum(1), mu.sum(1), c["a"].sum((1, 2)), ((tk[:, :, None] - c["k"]) * sa).sum((1, 2))])
    e = c["e"][:, 0, 0]
    k = np.argsort(e, kind="stable")
    return e[k], v[k]


def level_at(hist: tuple[np.ndarray, np.ndarray], u: np.ndarray, s: Level) -> np.ndarray:
    """[kills factor, assists factor] at each moment u, from games that ended by then."""
    from scipy.signal import lfilter
    e, v = hist
    lam = .5 ** (1 / s.hl)
    z = np.vstack([np.zeros(4), lfilter([1], [1, -lam], v, axis=0)])[np.searchsorted(e, u, side="right")]
    return np.column_stack([(z[:, 0] + s.m) / (z[:, 1] + s.m), (z[:, 2] + 2 * s.m) / (z[:, 3] + 2 * s.m)])


def with_level(q: dict, f: np.ndarray) -> dict:
    return {**q, "lift": f[:, 0], "sa": np.clip(q["sa"] * f[:, 1][:, None, None, None], .02, .95)}


def means(m: Model, q: dict) -> dict:
    """Expected count per player on map 1: {stat: [n, 2, 5]}, also given a loss or a win ({stat: ..., stat+'_by': [n, 2 sides, 2 outcomes, 5]})."""
    mu = team_kills(m, q)
    k = mu[..., None] * q["sk"]
    d = (mu[:, ::-1, ::-1] / (1 - m.exe))[..., None] * q["sd"]
    a = (mu[..., None] - k) * q["sa"]
    p = np.stack([np.column_stack([1 - q["p"], q["p"]]), np.column_stack([q["p"], 1 - q["p"]])], 1)[..., None]
    out = {s: (v * p).sum(2) for s, v in zip(STATS, (k, d, a))}
    return {**out, **{s + "_by": v for s, v in zip(STATS, (k, d, a))}}


def simulate(m: Model, q: dict, n: int = 10_000, maps: int | None = None, seed: int = 1, series: bool = True) -> dict:
    """Draws for one or more matches at once. q: `features`. -> {stat: int16 [matches, draws, maps, 10]}, "played": bool [matches, draws, maps], "blue": blue won the map.
    Maps after the series is decided are marked -1. series=False: map 1 only."""
    g = np.random.default_rng(seed)
    M = len(q["p"])
    bo = q["best_of"]
    maps = 1 if not series else maps or int(bo.max())
    p = np.empty((M, n))
    for b in np.unique(bo):
        i = bo == b
        a, lk = m.shape.get(int(b), (1., np.log(50.)))
        pe = 1 / (1 + np.exp(-a * np.log(np.clip(q["p"][i], .01, .99) / (1 - np.clip(q["p"][i], .01, .99)))))
        p[i] = g.beta(np.exp(lk) * pe[:, None], np.exp(lk) * (1 - pe[:, None]), (i.sum(), n)) if series else q["p"][i][:, None]
    mu = team_kills(m, q)                                                                # match, side, outcome
    form = np.exp(m.form * g.standard_normal((M, n, 2, 5))) if series and m.form else np.ones((1, 1, 2, 5))
    out = {s: np.full((M, n, maps, 10), -1, np.int16) for s in STATS}
    played, blue = np.zeros((M, n, maps), bool), np.zeros((M, n, maps), bool)
    wb, wr, need = np.zeros((M, n), int), np.zeros((M, n), int), (bo // 2 + 1)[:, None]
    ix = np.arange(M)[:, None]
    for j in range(maps):
        live = (wb < need) & (wr < need) & (j < bo[:, None])
        if (bo == 2).any():
            live |= (bo == 2)[:, None] & (j < 2)
        w = g.random((M, n)) < p
        o = np.stack([w, ~w], 2).astype(int)                                              # outcome per side
        common = g.standard_normal((M, n))
        lam = np.empty((M, n, 2))
        for s in (0, 1):
            sd, pc = m.own[o[:, :, s]], m.pace[o[:, :, s]]
            lam[:, :, s] = mu[ix, s, o[:, :, s]] * np.exp(pc * common + sd * g.standard_normal((M, n)) - (pc ** 2 + sd ** 2) / 2)
        tk = g.poisson(lam)
        kills = np.empty((M, n, 2, 5), int)
        for s in (0, 1):
            sk = q["sk"][ix, s, o[:, :, s]] * form[:, :, s]
            z = g.standard_gamma(m.conc_k * sk / sk.sum(2, keepdims=True)) + 1e-12
            kills[:, :, s] = g.multinomial(tk[:, :, s], z / z.sum(2, keepdims=True))
        for s in (0, 1):
            td = tk[:, :, 1 - s] + g.poisson(tk[:, :, 1 - s] * m.exe)
            sd = q["sd"][ix, s, o[:, :, s]]
            each = np.minimum(g.binomial(td // 5, m.even_d), np.floor(td * sd.min(2)).astype(int))   # rounds in which everyone dies once
            z = np.maximum(td[..., None] * sd - each[..., None], 0) + 1e-9
            out["deaths"][:, :, j, 5 * s:5 * s + 5] = each[..., None] + g.multinomial(td - 5 * each, z / z.sum(2, keepdims=True))
            r = q["sa"][ix, s, o[:, :, s]]
            r = g.beta(m.conc_a * r, m.conc_a * (1 - r))
            out["assists"][:, :, j, 5 * s:5 * s + 5] = g.binomial(tk[:, :, s, None] - kills[:, :, s], r)
            out["kills"][:, :, j, 5 * s:5 * s + 5] = kills[:, :, s]
        for s in STATS:
            out[s][:, :, j][~live] = -1
        played[:, :, j], blue[:, :, j] = live, w & live
        wb += w & live
        wr += ~w & live
    return {**out, "played": played, "blue": blue}


def total(x: np.ndarray, maps: int, unplayed: str = "void") -> np.ndarray:
    """Count over maps 1..maps, [..., draws, 10]; -1 where the bet has no result (rule `unplayed`, see UNPLAYED)."""
    if unplayed not in UNPLAYED:
        raise ValueError(f"unplayed must be one of {UNPLAYED}")
    v = x[..., :maps, :]
    if v.shape[-2] < maps:
        v = np.concatenate([v, np.full((*v.shape[:-2], maps - v.shape[-2], 10), -1, v.dtype)], -2)
    t = np.where(v >= 0, v, 0).sum(-2)
    bad = (v < 0).any(-2) if unplayed == "void" else (v < 0).all(-2)
    return np.where(bad, -1, t)


def distribution(t: np.ndarray, top: int = 60) -> np.ndarray:
    """P(count = 0..top | the bet has a result) per match and player: [..., 10, top + 1]."""
    v = np.clip(np.moveaxis(t, -1, -2), -1, top)
    f = np.stack([(v == i).mean(-1) for i in range(top + 1)], -1)
    return f / np.maximum(f.sum(-1, keepdims=True), 1e-12)


def over(pmf: np.ndarray, line) -> tuple[np.ndarray, np.ndarray]:
    """(chance over, chance under) of a line; a whole-number line can also tie."""
    i, line = np.arange(pmf.shape[-1]), np.asarray(line)[..., None]
    return (pmf * (i > line)).sum(-1), (pmf * (i < line)).sum(-1)


def save(m: Model, s: Setup, nm: dict, level: Level, path, note: str = "") -> None:
    import json
    from dataclasses import asdict
    f = lambda v: v.tolist() if isinstance(v, np.ndarray) else {str(k): f(x) for k, x in v.items()} if isinstance(v, dict) else [f(x) for x in v] if isinstance(v, (list, tuple)) else float(v) if isinstance(v, np.floating) else v
    d = dict(note=note, model=f(asdict(m)), setup=asdict(s), norms=f(nm), level=asdict(level))
    with open(path, "w", encoding="utf-8", newline="\n") as o:
        json.dump(d, o, indent=1)


def load(path) -> tuple[Model, Setup, dict, Level]:
    import json
    with open(path, encoding="utf-8") as o:
        d = json.load(o)
    a = d["model"]
    m = Model(**{**a, **{k: np.array(a[k]) for k in ("beta", "pace", "own", "conc_a")}, "shape": {int(k): tuple(v) for k, v in a["shape"].items()}})
    return m, Setup(**d["setup"]), {k: np.array(v) if isinstance(v, list) else v for k, v in d["norms"].items()}, Level(**d["level"])
