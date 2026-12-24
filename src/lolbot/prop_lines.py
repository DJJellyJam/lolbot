"""Entry tool for player lines (side project, paper only). The user types the lines in by hand or gives Claude a screenshot; nothing here
opens PrizePicks or any other site.

    python -m lolbot.prop_lines template                 an empty CSV to fill in: data/props/enter.csv
    python -m lolbot.prop_lines add data/props/enter.csv chances for every line, saved with the time (also lines the model doesn't like)
    python -m lolbot.prop_lines grade                    results of finished matches
    python -m lolbot.prop_lines report                   the 300-line rule, corrected and uncorrected model side by side

CSV, one row per line: entry (same text = same entry), player, team, stat (kills/deaths/assists), maps (1, 1-2, 1-3, 1-5), line,
pick (over/under/blank = only looked at), type (power/flex), payout (what is actually offered: 3 for a power play, or 3:2.25;2:1.25 for a flex play),
lineup_confirmed (yes/no). Only when the match isn't on the Leaguepedia schedule: opponent, start (UTC), best_of.

Shown and logged for each line: chance of over and under from the uncorrected model and from the one with the running level correction, for both
rules on maps that aren't played. Until the user has confirmed PrizePicks' rule, a line whose two results differ is marked UNCONFIRMED.
A line entered after the start is kept but never counts. No real-money suggestion comes from here (see `report`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lolbot import player_props as P

ROOT = Path(__file__).resolve().parents[2]
PROC, OUT, MODEL = ROOT / "data" / "processed", ROOT / "data" / "props", ROOT / "docs" / "props_model_2027.json"
LINES, GRADED, UNPRICED = OUT / "lines.jsonl", OUT / "graded.jsonl", OUT / "unpriced.jsonl"  # unpriced: rows no chance could be given for, as typed
COLS = ["entry", "player", "team", "stat", "maps", "line", "pick", "type", "payout", "lineup_confirmed", "opponent", "start", "best_of"]
MAPS = {"1": 1, "1-2": 2, "1-3": 3, "1-5": 5}
VERSIONS = ("plain", "corrected")
DRAWS = 20_000
MIN_LINES, MIN_MATCHES = 300, 60   # user, 2026-12-24


# ------------------------------------------------------------------ payouts

def payouts(kind: str, text, n: int) -> dict[int, float]:
    """{number of hits: multiple of the stake paid back}. '3' -> {n: 3}; '3:2.25;2:1.25' as written."""
    t = str(text).strip().lower().replace("x", "")
    if ":" in t:
        d = {int(a): float(b) for a, b in (z.split(":") for z in t.replace(",", ";").split(";") if z.strip())}
    else:
        d = {n: float(t)}
    if not d or max(d) > n or min(d.values()) < 0 or not all(np.isfinite(list(d.values()))):
        raise ValueError(f"payout '{text}' doesn't fit an entry with {n} picks")
    if n not in d:
        raise ValueError(f"payout '{text}' says nothing about {n} of {n} hits")
    return d


def break_even(pay: dict[int, float], n: int) -> float:
    """Chance per pick at which an entry of n equally likely, independent picks pays back exactly the stake."""
    from math import comb
    ev = lambda p: sum(comb(n, k) * p ** k * (1 - p) ** (n - k) * v for k, v in pay.items())
    lo, hi = 0., 1.
    if ev(1.) <= 1:
        return 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ev(mid) < 1 else (lo, mid)
    return hi


# ------------------------------------------------------------------ reading a line

def read(path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype=str, comment="#", skipinitialspace=True).rename(columns=lambda c: c.strip().lower())
    miss = [c for c in COLS[:10] if c not in d]
    if miss:
        raise ValueError(f"columns missing in {path}: {miss}")
    d = d.reindex(columns=COLS).astype(object).map(lambda v: v.strip() if isinstance(v, str) else None)
    return d[d.notna().any(axis=1)].astype(object).where(lambda x: x.notna(), None)


def check(r) -> str | None:
    """What is wrong with a row, or None."""
    if not r["player"] or not r["team"]:
        return "player or team missing"
    if str(r["stat"]).lower() not in P.STATS:
        return f"stat '{r['stat']}': must be one of {P.STATS}"
    if r["maps"] not in MAPS:
        return f"maps '{r['maps']}': must be one of {tuple(MAPS)} (Excel may have turned 1-2 into a date)"
    try:
        x = float(r["line"])
        if not 0 <= x < 200 or (2 * x) % 1:
            raise ValueError
    except (TypeError, ValueError):
        return f"line '{r['line']}' isn't a whole or half number"
    if r["pick"] and str(r["pick"]).lower() not in ("over", "under"):
        return f"pick '{r['pick']}': over, under or blank"
    if str(r["type"]).lower() not in ("power", "flex"):
        return f"type '{r['type']}': power or flex"
    if str(r["lineup_confirmed"]).lower() not in ("yes", "no"):
        return "lineup_confirmed: yes or no"
    return None


def find_match(r, idx: dict, sched: pd.DataFrame, now: pd.Timestamp) -> dict:
    """The team's next match on the schedule (from 6 hours ago on, so that a line entered late is recognised as late), or the one given in the CSV."""
    from lolbot.live import map_team
    team = map_team(r["team"], idx)[0]
    if team is None:
        raise ValueError(f"team '{r['team']}' not recognised")
    if r["opponent"] and r["start"]:
        opp = map_team(r["opponent"], idx)[0]
        if opp is None or opp == team:
            raise ValueError(f"opponent '{r['opponent']}' not recognised")
        return dict(team=team, opp=opp, start=pd.Timestamp(r["start"], tz="UTC") if pd.Timestamp(r["start"]).tzinfo is None else pd.Timestamp(r["start"]).tz_convert("UTC"), best_of=int(r["best_of"] or 3), source="csv")
    s = sched[(sched["start"] >= now - pd.Timedelta(hours=6)) & (sched["start"] <= now + pd.Timedelta(days=8))].sort_values("start")
    for x in s.itertuples():
        k = [map_team(n, idx)[0] if isinstance(n, str) else None for n in (x.Team1, x.Team2)]
        if team in k and None not in k and k[0] != k[1]:
            return dict(team=team, opp=k[1 - k.index(team)], start=x.start, best_of=int(float(x.BestOf)) if pd.notna(x.BestOf) and x.BestOf else 3, source="schedule")
    raise ValueError(f"no match of '{r['team']}' in the next 8 days on the schedule: fill in opponent, start (UTC) and best_of")


def find_player(name: str, team: str, pg: pd.DataFrame, now) -> tuple[str, int, bool]:
    """(player key, role, played for this team last). Exact name (without a team tag) among the last 400 days."""
    n = " ".join(name.lower().split())
    x = pg[(pg["date"] >= now - pd.Timedelta(days=400)) & pg["playername"].notna()]
    low = x["playername"].str.lower().str.strip()
    hit = x[(low == n) | low.str.endswith(" " + n)]
    if hit.empty:
        raise ValueError(f"player '{name}' not found in the last 400 days")
    here = hit[hit["team_key"] == team]
    if here.empty and hit["player_key"].nunique() > 1:
        raise ValueError(f"player '{name}' isn't known at this team and the name isn't unique")
    z = (here if len(here) else hit).sort_values("date").iloc[-1]
    return z["player_key"], P.POS.index(z["position"]), bool(len(here))


# ------------------------------------------------------------------ chances

def context(now: pd.Timestamp) -> dict:
    from lolbot.live import team_index
    games, tg, pg = (pd.read_parquet(PROC / f"{n}.parquet") for n in ("games", "team_games", "player_games"))
    games, tg, pg = (d[d["date"] < now] for d in (games, tg, pg))
    s = [pd.read_parquet(ROOT / "data" / "leaguepedia" / f"{n}.parquet") for n in ("schedule", "schedule_recent")]
    sched = pd.concat(s, ignore_index=True)
    sched["start"] = pd.to_datetime(sched["start"], utc=True)
    m, setup, nm, level = P.load(MODEL)
    since = now - pd.Timedelta(days=1100)
    d = P.rows(pg[pg["date"] >= since], games[games["date"] >= since])
    h = P.History(d, nm, setup)
    hist = P.level_history(m, h, d, (now - pd.Timedelta(days=200)).value)
    return dict(now=now, games=games, tg=tg, pg=pg, idx=team_index(tg, now), sched=sched.drop_duplicates(["Team1", "Team2", "start"]), model=m, level=level, history=h, hist=hist)


def match_chances(c: dict, ms: list[dict]) -> list[dict]:
    """Map chance and assumed lineups from the match model (read only)."""
    from lolbot import bmodel, live
    mu = pd.DataFrame([dict(team_a=x["team"], team_b=x["opp"], start=x["start"], best_of=x["best_of"], league=c["idx"][x["team"]].get("home", c["idx"][x["team"]]["league"])) for x in ms])
    f = live.features_for(mu, c["now"], c["games"], c["tg"], c["pg"], model="bavg")
    tr = bmodel.training_features()
    pr = bmodel.predict(f, tr[tr["date"] < c["now"]])
    return [dict(x, league=l, p=float(p), lineups=[list(a), list(b)]) for x, l, p, a, b in zip(ms, mu["league"], pr["p_game_a"], pr["lineup_a"], pr["lineup_b"])]


def simulate(c: dict, x: dict) -> dict[str, dict]:
    """{version: draws} for one match; x: team, opp, league, p, best_of, lineups. The team is the first five players."""
    u = c["now"].value - P.HOUR
    q = P.features(c["history"], pd.DataFrame([dict(u=u, league=x["league"], blue=x["team"], red=x["opp"], p=x["p"], best_of=x["best_of"], lineups=[[v if isinstance(v, str) else None for v in l] for l in x["lineups"]])]))
    f = P.level_at(c["hist"], np.array([u]), c["level"])
    seed = int(hashlib.sha1(f"{x['team']}{x['opp']}{x['start']}".encode()).hexdigest()[:8], 16)
    return {"plain": P.simulate(c["model"], q, DRAWS, seed=seed), "corrected": P.simulate(c["model"], P.with_level(q, f), DRAWS, seed=seed), "factor": f[0].round(4).tolist()}


def chances(sim: dict, stat: str, slot: int, maps: int, line: float) -> dict:
    """Over, under and tie for both versions and both rules on unplayed maps, and the chance that the bet counts under "void"."""
    out = {}
    for v in VERSIONS:
        for rule in P.UNPLAYED:
            t = P.total(sim[v][stat], maps, rule)[0, :, slot]
            ok = t >= 0
            out[f"{v}_{rule}"] = dict(over=round(float((t[ok] > line).mean()), 4), under=round(float((t[ok] < line).mean()), 4), counts=round(float(ok.mean()), 4)) if ok.any() else None
    return out


def hits(sim: dict, version: str, rule: str, stat: str, slot: int, maps: int, line: float, pick: str) -> np.ndarray:
    """Per draw 1 hit, 0 miss, -1 no result (void or tie)."""
    t = P.total(sim[version][stat], maps, rule)[0, :, slot]
    h = (t > line) if pick == "over" else (t < line)
    return np.where((t < 0) | (t == line), -1, h.astype(int))


def entry_value(H: list[np.ndarray], pay: dict[int, float]) -> dict:
    """An entry's expected return per unit staked from the joint draws. Draws in which a pick has no result are left out, because what the
    site then pays isn't confirmed."""
    a = np.stack(H)
    ok = (a >= 0).all(0)
    if not ok.any():
        return dict(all_hit=None, multiplied=None, ev=None, no_result=1.)
    k = a[:, ok].sum(0)
    return dict(all_hit=round(float((k == len(H)).mean()), 4), multiplied=round(float(np.prod(a[:, ok].mean(1))), 4), ev=round(float(np.select([k == n for n in pay], list(pay.values()), 0.).mean() - 1), 4), no_result=round(float(1 - ok.mean()), 4))


# ------------------------------------------------------------------ add

def add(d: pd.DataFrame, c: dict, matches=match_chances) -> tuple[list[dict], list[str]]:
    """Rows to log and problems. Nothing is dropped silently: a row that can't be read is returned as a problem and no line of its entry is priced as an entry."""
    now, bad, rows = c["now"], [], []
    for i, r in enumerate(d.to_dict("records")):
        try:
            w = check(r)
            if w:
                raise ValueError(w)
            m = find_match(r, c["idx"], c["sched"], now)
            key, role, here = find_player(r["player"], m["team"], c["pg"], now)
            rows.append(dict(r, i=i, m=m, key=key, role=role, here=here, stat=r["stat"].lower(), n_maps=MAPS[r["maps"]], x=float(r["line"]), pick=(r["pick"] or "").lower() or None, confirmed=r["lineup_confirmed"].lower() == "yes"))
        except ValueError as e:
            bad.append(f"row {i + 1} ({r['player']}, {r['stat']} {r['line']}): {e}")
    if not rows:
        return [], bad
    uniq = {(tuple(sorted((r["m"]["team"], r["m"]["opp"]))), r["m"]["start"]): r["m"] for r in rows}
    ms = dict(zip(uniq, matches(c, list(uniq.values()))))
    sims, out = {}, []
    for k, x in ms.items():
        for r in rows:  # a confirmed starter the model doesn't expect takes his place in the lineup
            if (tuple(sorted((r["m"]["team"], r["m"]["opp"]))), r["m"]["start"]) == k:
                s = 0 if r["m"]["team"] == x["team"] else 1
                r["k"], r["slot"], r["expected"] = k, 5 * s + r["role"], x["lineups"][s][r["role"]] == r["key"]
                if r["confirmed"] and not r["expected"]:
                    x["lineups"][s][r["role"]] = r["key"]
        sims[k] = simulate(c, x) if np.isfinite(x["p"]) else None
    size = d["entry"].value_counts().to_dict()
    for r in rows:
        x, s = ms[r["k"]], sims[r["k"]]
        if s is None:
            bad.append(f"row {r['i'] + 1} ({r['player']}): the match model has no probability for this match")
            continue
        n = size.get(r["entry"], 1)
        try:
            be = break_even(payouts(r["type"], r["payout"], n), n)
        except (ValueError, TypeError) as e:
            bad.append(f"row {r['i'] + 1} ({r['player']}): {e}; logged without a break-even")
            be = None
        ch = chances(s, r["stat"], r["slot"], r["n_maps"], r["x"])
        differ = any(ch[f"{v}_void"] != ch[f"{v}_played"] for v in VERSIONS)
        flag = [w for w, y in (("MAY NOT START: not in the expected lineup", not r["expected"] and not r["confirmed"]), ("not expected by the model, put in because you confirmed the lineup", not r["expected"] and r["confirmed"]), ("no game for this team yet", not r["here"]),
                               ("UNCONFIRMED: depends on the rule for unplayed maps", differ), ("the series can't reach these maps", r["n_maps"] > x["best_of"]), ("LATE: entered after the start, never counts", now >= x["start"])) if y]
        start = pd.Timestamp(x["start"])
        out.append(dict(id=hashlib.sha1(f"{now.isoformat()}|{r['i']}|{r['key']}|{r['stat']}|{r['maps']}|{r['x']}".encode()).hexdigest()[:12], row=r["i"], logged_at=now.isoformat(timespec="seconds"), entry=r["entry"], player=r["player"], player_key=r["key"], team=r["m"]["team"], opp=r["m"]["opp"],
                        match="|".join(r["k"][0]) + f"|{start:%Y-%m-%dT%H:%M}", start=start.isoformat(), best_of=x["best_of"], stat=r["stat"], maps=r["n_maps"], line=r["x"], pick=r["pick"], type=r["type"].lower(), payout=r["payout"], entry_size=n,
                        break_even=None if be is None else round(be, 4), lineup_confirmed=r["confirmed"], expected_starter=bool(r["expected"]), late=bool(now >= start), chances=ch, level=s["factor"], p_map=round(x["p"] if r["m"]["team"] == x["team"] else 1 - x["p"], 4),
                        model=model_id(), flags=flag, _hit=(r["k"], r["slot"])))
    entries(out, sims, bad)
    return out, bad


def unpriced(d: pd.DataFrame, out: list[dict], bad: list[str]) -> list[dict]:
    """The rows that got no chance, as typed, with the time and the reason: every line entered is kept."""
    done = {x["row"] for x in out}
    now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    return [dict(logged_at=now, **r, why=next((b for b in bad if b.startswith(f"row {i + 1} ")), "")) for i, r in enumerate(d.to_dict("records")) if i not in done]


def entries(out: list[dict], sims: dict, bad: list[str]) -> None:
    """The value of each whole entry with a pick on every line, at the payout actually offered."""
    for e, g in pd.Series(range(len(out))).groupby([str(x["entry"]) for x in out]):
        L = [out[i] for i in g]
        if len(L) != L[0]["entry_size"] or any(x["pick"] is None for x in L) or L[0]["entry"] is None:
            continue
        if len({str(x["payout"]) for x in L}) > 1:
            bad.append(f"entry {e}: the rows give different payouts; no value for the whole entry")
            continue
        try:
            pay = payouts(L[0]["type"], L[0]["payout"], len(L))
        except (ValueError, TypeError):
            continue
        for x in L:
            x["entry_value"] = {}
        for v in VERSIONS:
            for rule in P.UNPLAYED:
                H = []
                for x in L:
                    k, slot = x["_hit"]
                    h = hits(sims[k], v, rule, x["stat"], slot, x["maps"], x["line"], x["pick"])
                    # different matches are independent: each has its own random draws
                    H.append(h)
                for x in L:
                    x["entry_value"][f"{v}_{rule}"] = entry_value(H, pay)


def model_id() -> str:
    return hashlib.sha1(MODEL.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]


def show(out: list[dict]) -> str:
    s = []
    for x in out:
        be = x["break_even"]
        s.append(f"{x['player']} {x['stat']} {x['line']:g}, map{'s 1-' + str(x['maps']) if x['maps'] > 1 else ' 1'} (Bo{x['best_of']}, {x['start'][:16]} UTC)" + (f", your pick: {x['pick']}" if x["pick"] else ""))
        ch = x["chances"]
        same = ch["plain_void"] == ch["plain_played"] and ch["corrected_void"] == ch["corrected_played"]
        for rule in (("void",) if same else P.UNPLAYED):
            for v in VERSIONS:
                p = ch[f"{v}_{rule}"]
                if p is None:
                    continue
                e = "" if be is None else f" | needed {be:.1%} | edge over {p['over'] - be:+.1%}, under {p['under'] - be:+.1%}"
                s.append(f"   {'uncorrected' if v == 'plain' else 'corrected  '} over {p['over']:.1%}  under {p['under']:.1%}{e}" + ("" if same else f"   [{'void unless all maps are played (' + format(p['counts'], '.0%') + ')' if rule == 'void' else 'only played maps count'}: UNCONFIRMED]"))
        s += [f"   ! {f}" for f in x["flags"] if not f.startswith("UNCONFIRMED")]
    seen = set()
    for x in out:
        if x.get("entry_value") and x["entry"] not in seen:
            seen.add(x["entry"])
            for k, v in x["entry_value"].items():
                if v["ev"] is not None:
                    s.append(f"entry {x['entry']} ({x['type']}, pays {x['payout']}), {k.replace('plain', 'uncorrected').replace('_', ', ')}: all hit {v['all_hit']:.1%} (single chances multiplied: {v['multiplied']:.1%}), expected return {v['ev']:+.1%}" + (f", {v['no_result']:.0%} of cases without a full result left out" if v["no_result"] > .001 else ""))
    s.append("Paper only. No real-money suggestion before 300 graded lines from 60 matches beat the break-even (`report`).")
    return "\n".join(s)


# ------------------------------------------------------------------ grade and report

def _load(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.exists() else []


def _append(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")


def result(x: dict, games: pd.DataFrame, pg: pd.DataFrame) -> dict | None:
    """What happened to a line: the count under both rules (None = no result), or None while the match isn't complete in the data."""
    t = pd.Timestamp(x["start"])
    g = games[(games["date"] >= t - pd.Timedelta(hours=6)) & (games["date"] <= t + pd.Timedelta(hours=16))]
    g = g[[{a, b} == {x["team"], x["opp"]} for a, b in zip(g["blue_key"], g["red_key"])]].sort_values("date")
    g = g[~g["game"].duplicated()] if len(g) else g
    if g.empty:
        return None
    w = np.where(g["blue_key"] == x["team"], g["blue_win"], 1 - g["blue_win"]).astype(int)
    need = x["best_of"] // 2 + 1
    if max(w.sum(), len(w) - w.sum()) < need and len(w) < x["best_of"]:
        return None
    p = pg[pg["gameid"].isin(g["gameid"]) & (pg["player_key"] == x["player_key"]) & (pg["team_key"] == x["team"])].set_index("gameid")[x["stat"]]
    ids = g["gameid"].tolist()[:x["maps"]]
    played = [float(p[i]) for i in ids if i in p.index]
    out = dict(maps_played=len(g), maps_of_player=len(played), started=bool(ids) and ids[0] in p.index)
    full = len(ids) == x["maps"] and len(played) == x["maps"]
    return {**out, "void": sum(played) if full else None, "played": sum(played) if played else None}


def grade(lines: list[dict], done: set[str], games: pd.DataFrame, pg: pd.DataFrame) -> list[dict]:
    out = []
    for x in lines:
        if x["id"] not in done:
            r = result(x, games, pg)
            if r is not None:
                out.append(dict(id=x["id"], graded_at=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), result=r))
    return out


def rule_300(lines: list[dict], graded: list[dict], version: str, rule: str, n: int = 4000) -> dict:
    """The user's rule: at least 300 graded lines from at least 60 matches, and the picks beat their break-even with the 90% interval above it.
    A pick is the side the model puts above the break-even. Whole MATCHES are resampled, because lines of one match move together."""
    res, rows, seen = {g["id"]: g["result"] for g in graded}, [], set()
    for x in lines:
        r, c = res.get(x["id"]), x["chances"].get(f"{version}_{rule}")
        k = (x["match"], x["player_key"], x["stat"], x["maps"], x["line"])
        if x["late"] or r is None or r.get(rule) is None or c is None or x["break_even"] is None or r[rule] == x["line"] or k in seen:
            continue
        seen.add(k)  # the same line in several entries counts once
        up = r[rule] > x["line"]
        side = "over" if c["over"] >= c["under"] else "under"
        p = np.clip(c["over"] / (c["over"] + c["under"]), 1e-3, 1 - 1e-3)
        rows.append(dict(match=x["match"], be=x["break_even"], pick=c[side] > x["break_even"], hit=(side == "over") == up, ll=-np.log(p if up else 1 - p), p=p, up=up))
    d = pd.DataFrame(rows, columns=["match", "be", "pick", "hit", "ll", "p", "up"])
    out = dict(lines=len(d), matches=int(d["match"].nunique()), log_loss=float(d["ll"].mean()) if len(d) else None, over_said=float(d["p"].mean()) if len(d) else None, over_real=float(d["up"].mean()) if len(d) else None)
    b = d[d["pick"].astype(bool)]
    out.update(picks=len(b), pick_matches=int(b["match"].nunique()), hit=None, edge=None, lo=None, hi=None)
    if out["pick_matches"] >= 2:
        g = (b["hit"].astype(float) - b["be"]).groupby(b["match"]).agg(["sum", "size"])
        w = np.random.default_rng(1).multinomial(len(g), np.full(len(g), 1 / len(g)), n)
        e = (w @ g["sum"].to_numpy()) / (w @ g["size"].to_numpy())
        out.update(hit=float(b["hit"].mean()), edge=float(g["sum"].sum() / g["size"].sum()), lo=float(np.quantile(e, .05)), hi=float(np.quantile(e, .95)))
    out["passed"] = bool(out["lines"] >= MIN_LINES and out["matches"] >= MIN_MATCHES and out["lo"] is not None and out["lo"] > 0)
    return out


def report() -> str:
    L, G = _load(LINES), _load(GRADED)
    s = [f"{len(L)} lines logged, {sum(x['late'] for x in L)} of them late, {len(G)} graded. Paper only."]
    for rule in P.UNPLAYED:
        for v in VERSIONS:
            r = rule_300(L, G, v, rule)
            f = lambda x, p=".1%": "-" if x is None else format(x, p)
            s.append(f"{'uncorrected' if v == 'plain' else 'corrected':11s} rule '{rule}' (unconfirmed): {r['lines']}/{MIN_LINES} lines, {r['matches']}/{MIN_MATCHES} matches, log loss {f(r['log_loss'], '.4f')}, over said/real {f(r['over_said'])}/{f(r['over_real'])} | "
                     f"{r['picks']} picks, hit {f(r['hit'])}, above break-even {f(r['edge'], '+.1%')} [{f(r['lo'], '+.1%')}, {f(r['hi'], '+.1%')}] -> {'RULE MET' if r['passed'] else 'rule not met'}")
    return "\n".join(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("template", "add", "grade", "report"))
    ap.add_argument("file", nargs="?", default=str(OUT / "enter.csv"))
    ap.add_argument("--dry-run", action="store_true", help="show the chances, log nothing")
    a = ap.parse_args(argv)
    if a.what == "template":
        f = Path(a.file)
        if f.exists():
            print(f"{f} exists already; not overwritten")
            return 1
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(",".join(COLS) + "\n", encoding="utf-8")
        print(f"fill in {f}")
    elif a.what == "add":
        d = read(a.file)
        out, bad = add(d, context(pd.Timestamp.now(tz="UTC").floor("s")))
        print(show(out))
        for b in bad:
            print("PROBLEM", b)
        if not a.dry_run:
            _append(LINES, out)
            _append(UNPRICED, unpriced(d, out, bad))
            print(f"{len(out)} lines saved to {LINES}" + (f", {len(d) - len(out)} without a chance to {UNPRICED}" if len(d) > len(out) else ""))
        return int(bool(bad))
    elif a.what == "grade":
        if not LINES.exists():
            print("no lines entered yet")
            return 0
        games, pg = pd.read_parquet(PROC / "games.parquet"), pd.read_parquet(PROC / "player_games.parquet")
        g = grade(_load(LINES), {x["id"] for x in _load(GRADED)}, games, pg)
        _append(GRADED, g)
        print(f"{len(g)} lines graded\n" + report())
    else:
        print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
