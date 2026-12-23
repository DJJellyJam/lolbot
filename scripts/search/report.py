"""JOB 2: writes data/reports/model_search_2026-12-23.md and the short block at the top of the status report."""
import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

import engine as E
import ensemble as Z

TESTOUT = E.ROOT / "data" / "search_test"
REP = TESTOUT / "report.md" if E.TEST else E.ROOT / "data" / "reports" / "model_search_2026-12-23.md"
STATUS = TESTOUT / "status.md" if E.TEST else E.ROOT / "docs" / "status_report_2026-12-20.md"


def compare(p, q, seed=1):
    """p minus q on the same series: minor and all log loss, match days resampled. Negative = p is better."""
    s = E.data()["s"]
    ok = ~np.isnan(p) & ~np.isnan(q)
    d, day, mi = E.loss(p) - E.loss(q), pd.factorize(s["day"])[0], s["minor"].to_numpy()
    out = {}
    n = day.max() + 1
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 4000)
    for k, m in (("minor", ok & mi), ("all", ok), ("major", ok & ~mi)):
        a, c = np.bincount(day[m], d[m], n), np.bincount(day[m], minlength=n)
        b = (w @ a) / (w @ c)
        out[k] = dict(diff=float(d[m].mean()), ci90=[float(x) for x in np.quantile(b, [.05, .95])], ci98=[float(x) for x in np.quantile(b, [.0085, .9915])])
    return out


def luck(R, daily):
    """Best paired score over all screens, against the best expected if no trial were truly better."""
    from run import tid
    base = daily / f"{tid({}, 'screen')}.npy"
    rs = [r for r in R.done.values() if r["mode"] == "screen" and (daily / f"{r['id']}.npy").exists()]
    b0 = np.load(base).astype(float)
    n = R.done[tid({}, "screen")]["n_minor"]
    D = np.array([np.load(daily / f"{r['id']}.npy") for r in rs], dtype=np.float32) - b0.astype(np.float32)
    act = b0 != 0
    D = D[:, act]
    obs = D.sum(1) / n
    sane = obs < np.quantile(obs, .5)  # broken settings would only inflate the noise
    D = D[sane]
    D = D - D.mean(1, keepdims=True)
    k = D.shape[1]
    W = np.random.default_rng(3).multinomial(k, np.full(k, 1 / k), 400).astype(np.float32)
    best = (D @ W.T).min(0) / n
    return dict(trials=len(rs), best=float(obs.min()), luck_mean=float(best.mean()), luck_5pct=float(np.quantile(best, .05)))


f4 = lambda x: "–" if x is None or x != x else f"{x:.4f}"
sg = lambda x: f"{x:+.4f}".replace("-", "−")
ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"


def missing_table():
    f = E.ROOT / "data" / "search" / "missing_games.csv"
    if not f.exists():
        return ["Not available: the Leaguepedia download had not finished the game scoreboards."], None
    t = pd.read_csv(f)
    y = t.groupby(["year", "scope"])[["lp_games", "missing"]].sum().reset_index()
    L = ["| Year | Leagues | Games on Leaguepedia | Not in OE | Share |", "|---|---|---|---|---|"]
    L += [f"| {r.year} | {r.scope} | {r.lp_games:,} | {r.missing:,} | {r.missing / max(r.lp_games, 1):.0%} |" for r in y.itertuples()]
    for scope, title in (("minor", "Minor leagues OE covers (the leagues we bet on)"), ("major", "Major leagues"), ("not covered by OE", "Competitions with no OE league code (20 largest)")):
        x = t[t["scope"] == scope].pivot_table(index="name", columns="year", values=["missing", "lp_games"], aggfunc="sum").fillna(0)
        if x.empty:
            continue
        x = x.assign(tot=x["missing"].sum(axis=1)).sort_values("tot", ascending=False).head(40 if scope == "minor" else 20)
        ys = sorted(x["missing"].columns)
        L += ["", f"**{title}: games missing from OE / games on Leaguepedia**", "", "| League | " + " | ".join(map(str, ys)) + " | Missing in all |", "|---" * (len(ys) + 2) + "|"]
        L += [f"| {n} | " + " | ".join("–" if not r["lp_games"][k] else f"{int(r['missing'][k])}/{int(r['lp_games'][k])}" for k in ys) + f" | {int(r['tot'].iloc[0])} |" for n, r in x.iterrows()]
    m = t[t["scope"] == "minor"]
    return L, dict(missing=int(m["missing"].sum()), games=int(m["lp_games"].sum()), other=int(t.loc[t["scope"] == "not covered by OE", "missing"].sum()))


def verdicts(R, finalists):
    from run import DAILY, PRED, tid  # noqa: F401
    base, bs5 = dict(kind="avg", members=[[{}]]), dict(kind="avg", members=[[{}, *({"seed": s} for s in (11, 23, 37, 51))]])
    out = {}
    for mode in ("full", "confirm"):
        try:
            p0 = Z.combine(base, PRED, tid, mode)
        except Exception:
            out[mode] = None
            continue
        rows = {"Current model (baseline)": dict(score=E.score(p0))}
        for n, f in [("Current model, 5 seeds averaged", bs5), *finalists.items()]:
            try:
                p = Z.combine(f, PRED, tid, mode)
                need = [tid(m, mode) for g in f["members"] for m in g]
                rows[n] = dict(score=E.score(p), cmp=compare(p, p0), runs=f"{sum((PRED / f'{i}.npy').exists() for i in need)}/{len(need)}")
            except Exception as e:
                rows[n] = dict(error=repr(e)[:200])
        out[mode] = rows
    return out


def settings_text(c):
    x = {k: v for k, v in c.items() if E.BASE.get(k) != v and k != "seed"}
    return ", ".join(f"{k} {round(v, 4) if isinstance(v, float) else v}" for k, v in x.items()) or "the current settings"


def write(R, state, finalists, hard, final):
    from run import DAILY, IMPORTANCE
    v = verdicts(R, finalists)
    cf = v.get("confirm") or {}
    b = cf.get("Current model (baseline)", {}).get("score")
    passed, rows = [], []
    for n in finalists:
        r = cf.get(n, {})
        if b and "cmp" in r:
            m, al = r["cmp"]["minor"], r["cmp"]["all"]
            done = r["runs"].split("/")
            t = dict(minor=m["ci90"][1] < 0, all=al["diff"] <= 0, cal=r["score"]["ece"] <= b["ece"], strict=m["ci98"][1] < 0, complete=done[0] == done[1])
            r["tests"] = t
            if t["minor"] and t["all"] and t["cal"]:
                passed.append(n)
    best = min(passed, key=lambda n: cf[n]["score"]["minor"]) if passed else None
    try:
        lk = luck(R, DAILY)
    except Exception as e:
        lk = None
        state["notes"].append(f"luck check failed: {e!r}")
    miss, ms = missing_table()
    cnt = pd.Series([r["mode"] for r in R.done.values()]).value_counts().to_dict()
    S = []
    if not b or not any("cmp" in cf.get(n, {}) for n in finalists):
        S.append("The confirmation on 2024–25 was not completed, so **nothing can be proposed**.")
    elif best:
        r = cf[best]
        S.append(f"**{best} passes on 2024–25 and is proposed, not adopted:** minor-league log loss {f4(b['minor'])} → {f4(r['score']['minor'])}, difference {sg(r['cmp']['minor']['diff'])} {ci(r['cmp']['minor']['ci90'])}.")
    else:
        S.append("**No finalist passes on 2024–25: keep the current model.** " + "; ".join(f"{n} {sg(cf[n]['cmp']['minor']['diff'])} {ci(cf[n]['cmp']['minor']['ci90'])}" for n in finalists if "cmp" in cf.get(n, {})) + ".")
    S.append(f"{len(R.done):,} runs finished ({cnt.get('screen', 0):,} quick screens, {cnt.get('full', 0):,} full on 2022–23, {cnt.get('confirm', 0)} on 2024–25); {R.failed} failed.")
    if lk:
        S.append(f"Best quick screen: {sg(lk['best'])} against the current model; pure luck over {lk['trials']:,} trials would give about {sg(lk['luck_mean'])} (1 in 20: {sg(lk['luck_5pct'])}).")
    fu = v.get("full") or {}
    x = [(n, fu[n]["cmp"]["minor"]["diff"]) for n in ("Current model, 5 seeds averaged", *finalists) if "cmp" in fu.get(n, {})]
    S.append("On the search years 2022–23 (flattering, they were used to choose): " + "; ".join(f"{n} {sg(d)}" for n, d in x) + ".")
    S.append(f"Leaguepedia has {ms['missing']:,} games from 2020–25 in minor leagues OE covers that OE lacks ({ms['missing'] / max(ms['games'], 1):.0%}), plus {ms['other']:,} in competitions with no OE code." if ms else "The missing-games table is not ready.")
    L = ["# Model search, 2026-12-23", "", f"Written {datetime.now():%Y-%m-%d %H:%M} local by the unattended job{'' if final else ' (first version, job still running)'}. Plan and pass rules: research log, \"Model search, 2026-12-23\".", "",
         "## Summary", "", *[f"{i}. {s}" for i, s in enumerate(S, 1)], "", "## Baseline and finalists", "",
         "Log loss, lower is better. Difference = finalist minus current model on the same series, 90% interval, match days resampled.", ""]
    for mode, title in (("confirm", "Confirmation, 2024–25: roster-adjusted lineups. This window has served as a gate many times before, so it is not fresh evidence"),
                        ("full", "Search window, 2022–23: previous lineups for every model, because roster moves are only known from mid-2023")):
        L += [f"**{title}.**", ""]
        if not v.get(mode):
            L += ["Not completed.", ""]
            continue
        L += ["| Model | Minor leagues | Difference, minor | All series | Difference, all | Calibration error | Runs |", "|---|---|---|---|---|---|---|"]
        for n, r in v[mode].items():
            if "error" in r:
                L.append(f"| {n} | not finished: {r['error']} | | | | | |")
                continue
            s, c = r["score"], r.get("cmp")
            L.append(f"| {n} | {f4(s['minor'])} | " + (f"{sg(c['minor']['diff'])} {ci(c['minor']['ci90'])}" if c else "") + f" | {f4(s['all'])} | " + (f"{sg(c['all']['diff'])} {ci(c['all']['ci90'])}" if c else "") + f" | {f4(s['ece'])} | {r.get('runs', '1/1')} |")
        s = v[mode]["Current model (baseline)"]["score"]
        L += ["", f"{s['n']:,} series, {s['n_minor']:,} in minor leagues.", ""]
    L += ["**Pass rules on 2024–25**", "", "| Finalist | Minor 90% interval below 0 | All-series not worse | Calibration not worse | Also at 98.3% (three finalists) | Result |", "|---|---|---|---|---|---|"]
    yn = lambda z: "yes" if z else "no"
    for n in finalists:
        t = cf.get(n, {}).get("tests")
        L.append(f"| {n} | {yn(t['minor'])} | {yn(t['all'])} | {yn(t['cal'])} | {yn(t['strict'])} | {'**proposed**' if n in passed else 'not passed'}{'' if t['complete'] else ' (some runs missing)'} |" if t else f"| {n} | not finished | | | | |")
    L += ["", "What the finalists are:"]
    for n, f in finalists.items():
        L.append(f"- **{n}:** " + (f"{len(f['members'])} members, {sum(len(g) for g in f['members'])} runs: {', '.join(f.get('names', []))}" + (f"; last weights {f['last_weights']}" if f.get("last_weights") else "") if f.get("names") else "") + (f"settings: {settings_text(f['members'][0][0])}" if not f.get("names") else ""))
    L += ["", "The exact settings are in `data/search/finalists.json`.", "", "## Luck check", ""]
    L += ([f"- {lk['trials']:,} quick screens were compared with the current model on the same 2022–23 minor-league series.", f"- Best difference: **{sg(lk['best'])}**. If no setting were truly better, the best of that many would average {sg(lk['luck_mean'])}, and 1 time in 20 reach {sg(lk['luck_5pct'])}.",
           "- " + ("The best result is beyond luck, so part of the gain on 2022–23 is real." if lk["best"] < lk["luck_5pct"] else "The best result is within what luck can give.") + " Its size is still flattered by picking the best."] if lk else ["Not available."])
    L += ["", "## Which settings mattered", "", "Share = how much of the explained score difference a setting accounts for, over all quick screens of that step. R² near 0 means the settings hardly matter.", ""]
    imp = IMPORTANCE or (json.loads((E.ROOT / "data/search/importance.json").read_text(encoding="utf-8")) if (E.ROOT / "data/search/importance.json").exists() else {})
    for st, d in imp.items():
        L += [f"**{st}** ({d['n']} trials, R² {d['oob_r2']})", "", "| Setting | Share | Best quarter of its range | Median score there | Median in its worst quarter |", "|---|---|---|---|---|"]
        L += [f"| {r['setting']} | {r['share']:.0%} | {r['best_range']} | {r['best_median']:.4f} | {r['worst_median']:.4f} |" for r in d["rows"][:12]] + [""]
    if state.get("stages"):
        L += ["**Step by step (full runs, 2022–23 minor leagues)**", "", "| Step | Screens | Full runs | Before | Best |", "|---|---|---|---|---|"]
        L += [f"| {n} | {d['screens']} | {d['fulls']} | {f4(d['centre'])} | {f4(d['best'])} |" for n, d in state["stages"].items()] + [""]
    if state.get("groups"):
        L += ["**Dropping one feature group at a time** (3 seeds; plus = worse without it)", "", "| Group | Change in minor log loss |", "|---|---|"]
        L += [f"| {g} | {sg(d['change'])} |" for g, d in sorted(state["groups"].items(), key=lambda z: -z[1]["change"])]
        L += ["", f"Groups that hurt with every seed: {', '.join(state.get('hurt') or []) or 'none'}.", ""]
    if state.get("ensembles"):
        L += ["**Averages and stacking (2022–23)**", "", "| Combination | Minor | All | Calibration error |", "|---|---|---|---|"]
        L += [f"| {r['name']} | {f4(r['minor'])} | {f4(r['all'])} | {f4(r['ece'])} |" for r in state["ensembles"]] + [""]
    L += ["## Games missing from OE", "", *miss, "", "Matched on the ten champions and the start time (36 hours). Leaguepedia games without full pick data can't be matched and count as missing.", ""]
    L += ["## Failed or cut short", "", f"- Failed trials: {R.failed}."]
    L += [f"- {n}" for n in state["notes"]] or ["- Nothing else."]
    lp = E.ROOT / "logs" / "search" / "lp_history.log"
    if lp.exists():
        t = lp.read_text(encoding="utf-8", errors="replace")
        H = E.ROOT / "data" / "leaguepedia" / "history"
        L.append(f"- Leaguepedia: {len(list(H.glob('games_*')))} of 72 months of game scoreboards and {len(list(H.glob('players_*')))} of 72 months of player rows stored; {t.count('rate limited')} rate-limit pauses, {len(re.findall('FAILED', t))} failed requests.")
    L += ["", "## Recommendation", ""]
    if best:
        t = cf[best]["tests"]
        L += [f"- Consider **{best}**. " + ("It also holds at the stricter 98.3% level." if t["strict"] else "It doesn't hold at the stricter 98.3% level that allows for three finalists, so treat it as weak evidence."),
              "- Adopting it needs your OK, a live version of the code, both dry runs and a refit of the calibration, all before January 15."]
        s5 = cf.get("Current model, 5 seeds averaged", {}).get("cmp")
        if s5:
            L.append(f"- For comparison, averaging five seeds of the current model changes minor-league log loss by {sg(s5['minor']['diff'])} {ci(s5['minor']['ci90'])}. That needs no new settings.")
    else:
        L += ["- Keep the current model for the January 15 freeze."]
    L += ["- A better log loss is not a betting edge: no market prices were used here."]
    if ms:
        L += [f"- Missing games: worth testing as a separate step whether adding the {ms['missing']:,} minor-league games to the ratings helps. Nothing was merged."]
    REP.parent.mkdir(parents=True, exist_ok=True)
    tmp = REP.with_suffix(".tmp")
    tmp.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, REP)
    if final:
        t = STATUS.read_text(encoding="utf-8")
        blk = "<!-- model-search -->\n## Model search (2026-12-23, unattended job)\n\n" + "\n".join(f"- {s}" for s in S) + "\n- Full report: `data/reports/model_search_2026-12-23.md`. The live model, strategy and scheduled tasks are unchanged. M2 and M3 are next.\n<!-- /model-search -->\n\n"
        t = re.sub(r"<!-- model-search -->.*?<!-- /model-search -->\n\n", "", t, flags=re.S)
        i = t.index("## Summary (")
        tmp = STATUS.with_suffix(".tmp")
        tmp.write_text(t[:i] + blk + t[i:], encoding="utf-8", newline="\n")
        os.replace(tmp, STATUS)
    print("report written", REP, flush=True)
