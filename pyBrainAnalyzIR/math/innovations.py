"""AR innovations model (port of nirs.math.innovations)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.signal import lfilter


def innovations(Y, pmax):
    """Remove serial correlation using the global BIC-minimum AR model up to ``pmax``.

    Args:
        Y: array (time, n_signals).
        pmax: maximum AR model order considered.

    Returns:
        yfilt: whitened (innovations) signals, same shape as Y.
        f: list with one whitening filter per column, ``[1, -a1, ..., -a_pmax]``
           (zero-padded to length pmax + 1).
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.shape[0] < 2:
        raise ValueError("AR innovations require at least two time samples.")
    pmax = max(0, int(min(Y.shape[0] - 2, round(pmax))))

    yfilt = np.full(Y.shape, np.nan)
    f = []
    for i in range(Y.shape[1]):
        y = Y[:, i] - Y[:, i].mean()
        series = pd.Series(y)
        models = [sm.tsa.AutoReg(series, lags=order).fit()
                  for order in range(pmax + 1)]
        model = min(models, key=lambda fitted: fitted.bic)
        coefs = np.asarray(model.params)[1:]
        fi = np.zeros(pmax + 1)
        fi[0] = 1
        fi[1:len(coefs) + 1] = -coefs
        f.append(fi)
        yfilt[:, i] = lfilter(fi, [1], y)
    return yfilt, f
