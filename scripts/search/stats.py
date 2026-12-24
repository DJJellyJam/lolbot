"""Small statistics for part N: day bootstrap of a paired difference, and blend weights with standard errors."""
import numpy as np
import pandas as pd


def boot(d, day, level=.9, n=4000, seed=1):
    k = pd.factorize(day)[0]
    m = k.max() + 1
    s, c = np.bincount(k, d, m), np.bincount(k, minlength=m)
    w = np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), n)
    b = (w @ s) / (w @ c)
    return float(np.mean(d)), *(float(x) for x in np.quantile(b, [(1 - level) / 2, (1 + level) / 2]))


def weights(d):
    from lolbot.backtest import _logit
    from lolbot.season_report import fit
    b, se = fit(np.c_[_logit(d["p_mkt"]), _logit(d["p_model"])], d["won"])
    return dict(n=len(d), mkt=(float(b[0]), float(se[0])), model=(float(b[1]), float(se[1])))
