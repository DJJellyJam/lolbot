"""B2: ratings that treat rebuilt teams differently, and more uncertainty at the start of a season.

  python scripts/improve/b2_arms.py run <box> <name>         one rating variant -> <box>/pred_b2_<name>.parquet
  python scripts/improve/b2_arms.py report <box> [2024-25 <variant> <c> <k>]
"""
import bisect
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

# w1: weight of the player ratings when all five starters are new to the team (now: the same w for everyone).
# reset: pull of the team rating to the league's mean after a break of 21 days, times the share of the lineup that changed (now: a fixed yearly pull).
ARMS = {"same": {}, "w_up": dict(w1=1.), "w_down": dict(w1=.7), "reset_3": dict(reset=.3), "reset_6": dict(reset=.6), "reset_9": dict(reset=.9)}
BREAK = 21


class Ratings:
    """The engine's rating loop with both changes; with neither it must give the engine's numbers."""

    def __init__(s, c, w1=None, reset=None):
        import engine as E
        D = s.D = E.data()
        g = D["g"]
        s.c, s.w1, s.reset = c, w1, reset
        s.L = [0.] * (D["lg"].max() + 1)
        s.P, s.T = E.Pool(D["np"], c["off_p"], c["reg_p"], s.L, len(s.L)), E.Pool(D["nt"], c["off_t"], 0. if reset is not None else c["reg_t"], s.L, len(s.L))
        s.lgs, s.day, s.yr, s.y, s.mg = D["lg"].tolist(), D["day"].tolist(), g["date"].dt.year.tolist(), g["blue_win"].tolist(), g["margin"].fillna(7).tolist()
        s.lin, s.team, s.away = [x.tolist() for x in D["lin"]], [x.tolist() for x in D["team"]], D["away"].tolist()
        s.mult = [1 + (c["new_mult"] - 1) * (np.exp(-i / max(c["new_games"], 1)) if c["smooth_new"] else i < c["new_games"]) for i in range(401)]
        s.games, s.last, s.five = {}, {}, {}   # (player, team) -> games; team -> day and lineup of its last game

    def team_value(s, t, lg, now, yr, five):
        r = s.T.value(t, lg, now, yr)
        if s.reset is not None and t in s.last and now - s.last[t] >= BREAK and five:
            m = s.T.mean(lg, now)
            if m is not None:
                r = m + (r - m) * (1 - s.reset * (1 - len(set(five) & set(s.five[t])) / 5))
        return r

    def strength(s, t, five, ratings, r):
        """five: engine numbers of the known starters; ratings: theirs, unknown starters included."""
        if not ratings:
            return r
        w = s.c["w"]
        if s.w1 is not None:
            new = (5 - sum(s.games.get((p, t), 0) >= 10 for p in five)) / 5
            w = w + (s.w1 - w) * new
        return w * sum(ratings) / len(ratings) + (1 - w) * r

    def step(s, i):
        c, now, lg, yy = s.c, s.day[i], s.lgs[i], s.yr[i]
        tm = [x[i] for x in s.team]
        ps = [[p for p in x[i] if p >= 0] for x in s.lin]
        tr = []
        for t, q in zip(tm, ps):
            v = s.team_value(t, lg, now, yy, q)
            s.T.get(t, lg, now, yy)
            s.T.r[t] = v
            tr.append(v)
        st = [s.strength(t, q, [s.P.get(p, lg, now, yy) for p in q], r) for t, q, r in zip(tm, ps, tr)]
        gap = st[0] - st[1]
        for t, q in zip(tm, ps):
            s.last[t], s.five[t] = now, q
        if s.y[i] == s.y[i]:
            e = (s.y[i] - 1 / (1 + 10 ** (-(gap + c["blue_adv"]) / 400))) * (1 - c["mov"] + c["mov"] * s.mg[i] / 7)
            if c["k_league"]:
                hb, hr = s.T.home[tm[0]], s.T.home[tm[1]]
                if hb >= 0 and hr >= 0 and hb != hr:
                    s.L[hb] += c["k_league"] * e
                    s.L[hr] -= c["k_league"] * e
            for sg, t, q in ((1, tm[0], ps[0]), (-1, tm[1], ps[1])):
                for pool, k, es in ((s.T, c["k_team"], (t,)), (s.P, c["k_player"], q)):
                    for x in es:
                        pool.r[x] = pool.cur(x) + sg * k * e * s.mult[min(pool.n[x], 400)]
                        pool.n[x] += 1
                        if not s.away[lg] or pool.home[x] < 0:
                            pool.home[x] = lg if not s.away[lg] else -1
                        if pool.home[x] >= 0:
                            pool.snap[x] = s.L[pool.home[x]]
                        pool.seen[lg][x] = now
        for t, q in zip(tm, ps):
            for p in q:
                s.games[p, t] = s.games.get((p, t), 0) + 1
        return gap

    def save(s):
        import asof as A
        return A.snapshot(s.P, s.T, s.L), dict(s.games), dict(s.last), dict(s.five)

    def load(s, z):
        import asof as A
        A.restore(s.P, s.T, s.L, z[0])
        s.games, s.last, s.five = z[1:]


def patch(kw):
    """Put the variant in place of the engine's training ratings and of the ratings as of the prediction time."""
    import asof as A
    import engine as E
    old = E.ratings

    def ratings(c, alt="last", end=None):
        z = Ratings(c, **kw)
        n = len(z.day) if end is None else int((z.D["g"]["date"] < E.ts(end)).sum())
        return np.array([z.step(i) for i in range(n)]), old(c, alt, end)[1]  # the second (6 h before) isn't used here

    def rate(c, J, rec):
        t = A.tables()
        D, g = t["D"], t["g"]
        code = {k: v for si, s in enumerate(("blue", "red")) for pi, p in enumerate(A.POS) for k, v in zip(g[f"{s}_{p}"], D["lin"][si][:, pi]) if v >= 0}
        z = Ratings(c, **kw)
        order, out, done, n = np.argsort(J["U"].to_numpy(), kind="stable"), np.full(len(J), np.nan), 0, len(g)
        start, end, U_, R_, post = t["start"], t["end"], J["U"].to_numpy(), J["row"].to_numpy(), int(J["post"].iloc[0])
        i = 0
        while i < len(order):
            U = U_[order[i]]
            while done < n and end[done] <= U - post:
                z.step(done)
                done += 1
            extra = [k for k in range(done, bisect.bisect_left(start, U)) if end[k] <= U - post]
            keep = z.save() if extra else None
            for k in extra:
                z.step(k)
            while i < len(order) and U_[order[i]] == U:
                j = order[i]
                row = R_[j]
                now, lg, yr, v = z.day[row], z.lgs[row], z.yr[row], []
                for si in (0, 1):
                    q, five = [], []
                    for x in rec["lineup"][j][si]:
                        if x is None:
                            continue
                        if x in code:
                            five.append(code[x])
                            q.append(z.P.value(code[x], lg, now, yr))
                        else:
                            m = z.P.mean(lg, now)
                            q.append(m - z.P.off if m is not None else 1400.)
                    tm = z.team[si][row]
                    v.append(z.strength(tm, five, q, z.team_value(tm, lg, now, yr, five)))
                out[j] = v[0] - v[1]
                i += 1
            if keep:
                z.load(keep)
        return out

    E.ratings, A.rate = ratings, rate


def member(box, which, J, rec, kw):
    H.setup(box)
    patch(kw)
    return H.member(box, which, J, rec)


def run(box, name):
    from concurrent.futures import ProcessPoolExecutor
    b = H.setup(box)
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    with ProcessPoolExecutor(2) as ex:
        x = [f.result() for f in [ex.submit(member, box, w, J, rec, ARMS[name]) for w in ("lgb", "logit")]]
    H.series(J, H.mix(*x)).to_parquet(b / f"pred_b2_{name}.parquet", index=False)
    print("done", name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":  # the class without changes gives the engine's ratings
        H.setup(sys.argv[2])
        import engine as E
        c = {**E.BASE, **H.configs()["lgb"]}
        c2 = c
        z = Ratings(c2)
        a = np.array([z.step(i) for i in range(15000)])
        print("largest difference in 15,000 games:", np.abs(a - E.ratings(c, "roster", H.END)[0][:15000]).max())
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        from b2_report import main
        main(*sys.argv[2:])
