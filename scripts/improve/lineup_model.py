"""B1: who starts game 1? Candidates and their chances, using only what is known at the update before (24 h before the match).

  python scripts/improve/lineup_model.py log  <box>           every appearance (OE + Leaguepedia games OE lacks) -> <box>/appear.pkl
  python scripts/improve/lineup_model.py cand <box> <k> <n>    candidates of the k-th of n parts of the teams   -> <box>/cand_<k>.parquet
"""
import glob
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
sys.path.insert(0, str(H.ROOT / "src"))
from lolbot import lineup_guess as LG  # noqa: E402
from lolbot.lineup_guess import FEATS, POS  # noqa: E402

ROOT = H.ROOT


def appearances(box):
    b = H.setup(box)
    pg = pd.read_parquet(b / "proc" / "player_games.parquet", columns=["gameid", "date", "side", "position", "champion", "player_key", "team_key"])
    gm = pd.read_parquet(b / "proc" / "games.parquet", columns=["gameid", "date", "gamelength"])
    L = ROOT / "data" / "leaguepedia" / "history"
    lg = pd.concat([pd.read_parquet(f, columns=["GameId", "DateTime_UTC", "Gamelength_Number", "Team1", "Team2", "Team1Picks", "Team2Picks"]) for f in sorted(glob.glob(str(L / "games_202[0-5]-*.parquet")))]).dropna(subset=["GameId"]).drop_duplicates("GameId")
    lp = pd.concat([pd.read_parquet(f, columns=["GameId", "Link", "Side", "Role"]) for f in sorted(glob.glob(str(L / "players_202[0-5]-*.parquet")))]).drop_duplicates(["GameId", "Side", "Role"])
    (b / "appear.pkl").write_bytes(pickle.dumps(LG.appearances(pg, gm, lg, lp)))


def candidates(box, k, n):
    b = H.setup(box)
    import asof as A
    import engine as E
    import run as R
    R.low_priority()
    J, rec = pickle.loads((b / "jobs.pkl").read_bytes())
    ap, names = pickle.loads((b / "appear.pkl").read_bytes())
    g = A.tables()["g"]
    pg = pd.read_parquet(b / "proc" / "player_games.parquet", columns=["player_key", "playername", "team_key", "teamname", "date"])
    W = LG.World(ap, names, pg, pd.read_parquet(b / "proc" / "roster_changes.parquet"))
    lg, minor = g["league"].to_numpy(), E.data()["minor"]
    op = LG.openings(lg, A.tables()["start"])
    tk = {s: g[f"{s}_key"].to_numpy() for s in ("blue", "red")}
    act = {s: g[[f"{s}_{p}" for p in POS]].to_numpy(object) for s in ("blue", "red")}
    mine = set(sorted({x for s in tk for x in tk[s][J["row"]]})[k::n])
    out = []
    for j, (row, U, st) in enumerate(zip(J["row"], J["U"], J["T"])):
        for si, s in enumerate(("blue", "red")):
            if tk[s][row] in mine:
                truth = act[s][row]
                out += [[j, si, p, float(p == truth[r]), *f] for r, p, *f in W.candidates(tk[s][row], rec["lineup"][j][si], U, st, LG.opening(op, lg[row], st), minor[row])]
    d = pd.DataFrame(out, columns=["job", "side", "player", "y"] + FEATS).drop(columns="same_league")
    d.to_parquet(b / f"cand_{k}.parquet", index=False)
    print(k, "rows", len(d), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "log":
        appearances(sys.argv[2])
    else:
        candidates(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
