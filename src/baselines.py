"""Engineering and physics ROP baselines.

Every model takes (train, test) and returns predicted ROP (ft/hr) for the test rows.
Inputs available in the FORGE file: depth, WOB (klb), RPM, surface torque (psi), flow (gpm).
Bit diameter is constant within a section, so it is absorbed into each fitted constant.

Models
  persistence   median ROP of the last 100 ft (not physics; the bar to beat)
  bingham       Bingham (1964): ROP = K * W^a * N            (K, a fitted; RPM exponent fixed at 1)
  maurer        Maurer (1962): ROP = K * W^2 * N              (only K fitted; exponents from theory)
  power_law     generalised Bingham: ROP = K * W^a * N^b       (K, a, b fitted)
  bourgoyne     Bourgoyne & Young (1974), reduced:
                ln ROP = a1 + a2*depth + a5*ln W + a6*ln N + a8*flow
                (pore-pressure, overbalance and bit-wear terms dropped: not in the data)
  teale_energy  Teale (1965) mechanical specific energy, rotary term: the energy per foot
                N*T/ROP is treated as a rock property and carried forward from recent footage,
                so ROP = N*T / recent median(N*T/ROP)
"""
import numpy as np
import pandas as pd

LOOKBACK_FT = 100


def _recent(train: pd.DataFrame, ft: float) -> pd.DataFrame:
    return train[train.depth_ft > train.depth_ft.max() - ft]


def _lstsq(X_train, y_train, X_test):
    coef, *_ = np.linalg.lstsq(X_train, y_train, rcond=None)
    return X_test @ coef


def persistence(train, test):
    return np.full(len(test), _recent(train, LOOKBACK_FT).rop_fph.median())


def bingham(train, test):
    # ln(ROP/N) = ln K + a ln W
    def X(d): return np.column_stack([np.ones(len(d)), np.log(d.wob_klb)])
    y = np.log(train.rop_fph / train.rpm)
    return np.exp(_lstsq(X(train), y, X(test))) * test.rpm.to_numpy()


def maurer(train, test):
    # ln ROP - 2 ln W - ln N = ln K  (fit K as the median, robust to outliers)
    lnK = np.median(np.log(train.rop_fph) - 2 * np.log(train.wob_klb) - np.log(train.rpm))
    return np.exp(lnK) * test.wob_klb.to_numpy() ** 2 * test.rpm.to_numpy()


def power_law(train, test):
    def X(d): return np.column_stack([np.ones(len(d)), np.log(d.wob_klb), np.log(d.rpm)])
    return np.exp(_lstsq(X(train), np.log(train.rop_fph), X(test)))


def bourgoyne(train, test):
    def X(d): return np.column_stack([np.ones(len(d)), d.depth_ft / 1000,
                                      np.log(d.wob_klb), np.log(d.rpm / 60), d.flow_gpm / 1000])
    return np.exp(_lstsq(X(train), np.log(train.rop_fph), X(test)))


def teale_energy(train, test):
    r = _recent(train, LOOKBACK_FT)
    energy = np.median(r.rpm * r.torque_psi / r.rop_fph)
    return (test.rpm * test.torque_psi).to_numpy() / energy


PHYSICS = {"bingham": bingham, "maurer": maurer, "power_law": power_law, "bourgoyne": bourgoyne}
OTHER = {"persistence": persistence, "teale_energy": teale_energy}
