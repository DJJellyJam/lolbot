"""Part C: the player model for 2027, fitted once on everything up to December 2026 with the settings of the test -> docs/props_model_2027.json"""
import json
import pickle
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

b = H.setup("b26")
from lolbot import player_props as P  # noqa: E402
from lolbot.series_shape import _observed_index, fit as sfit  # noqa: E402

z = pickle.load(open(b / "props.pkl", "rb"))
s = P.Setup(**json.loads((b / "props_setup.json").read_text()))
q = P.features(P.History(z["d"], z["nm"], s), z["m"])
w, bo, sh = z["win"], z["m"]["best_of"].to_numpy(), {}
for n in (3, 5):
    j = bo == n
    sh[n] = sfit(q["p"][j], _observed_index((w[j] == 1).sum(1), (w[j] == 0).sum(1), n), n)
m = P.Model.fit(q, dict(win=w[:, 0], **{k: z["y"][k][:, 0] for k in "kda"}), sh, z["nm"]["exe"])
P.save(m, s, z["nm"], P.Level(), H.ROOT / "docs" / "props_model_2027.json", note=f"fitted on {len(w)} matches, {pd.Timestamp(z['J']['T'].min()):%Y-%m-%d} to {pd.Timestamp(z['J']['T'].max()):%Y-%m-%d}; settings from 2022-23")
print(m)
