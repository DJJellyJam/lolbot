"""B1/B2: Leaguepedia roster moves of 2019-07 to 2023-09, which the live file (from 2023-10) lacks. One file per quarter, restartable."""
from pathlib import Path

import pandas as pd

from lolbot import leaguepedia as L

OUT = Path(__file__).resolve().parents[2] / "data" / "leaguepedia" / "moves"
q = pd.date_range("2019-07-01", "2023-10-01", freq="QS")
for a, b in zip(q[:-1], q[1:]):
    f = OUT / f"moves_{a:%Y-%m}.parquet"
    if f.exists():
        continue
    rows = L.cargo("RosterChanges", "Date_Sort,Player,Team,Direction,Role,RoleModifier,Status",
                   where=f"Date_Sort >= '{a:%Y-%m-%d}' AND Date_Sort < '{b:%Y-%m-%d}' AND Role IN ('Top','Jungle','Mid','Bot','Support')", order_by="Date_Sort,Player,Team,Direction")
    d = pd.DataFrame(rows).rename(columns={"Date Sort": "date", "Player": "player", "Team": "team", "Direction": "direction", "Role": "role", "RoleModifier": "role_modifier", "Status": "status"})
    d = d.drop(columns=[c for c in d.columns if c.endswith("__precision")])
    d["date"] = pd.to_datetime(d["date"], utc=True, errors="coerce")
    d.to_parquet(f, index=False)
    print(f.name, len(d), flush=True)
print("done", flush=True)
