"""Frozen 18-dimensional XYZ statistics used by Rig Extra Trees v1."""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = tuple(
    f"{axis}_{name}"
    for axis in "xyz"
    for name in ("ac_rms", "peak_to_peak", "kurtosis", "crest_factor",
                 "p99_abs_ac", "near_range_fraction")
)


def xyz_features(corrected_xyz_g, nominal_xyz_g):
    corrected = np.asarray(corrected_xyz_g, dtype=np.float64)
    nominal = np.asarray(nominal_xyz_g, dtype=np.float64)
    if corrected.shape != (1024, 3) or nominal.shape != corrected.shape:
        raise ValueError("Rig Extra Trees requires 1024 simultaneous XYZ samples")
    if not np.isfinite(corrected).all() or not np.isfinite(nominal).all():
        raise ValueError("Non-finite XYZ window")
    ac = corrected - corrected.mean(axis=0)
    rms = np.sqrt(np.mean(ac**2, axis=0))
    kurt = np.divide(np.mean(ac**4, axis=0), rms**4,
                     out=np.zeros(3), where=rms > 1e-12)
    crest = np.divide(np.abs(ac).max(axis=0), rms,
                      out=np.zeros(3), where=rms > 1e-12)
    vector = np.column_stack((rms, np.ptp(corrected, axis=0), kurt, crest,
                              np.quantile(np.abs(ac), .99, axis=0),
                              (np.abs(nominal) >= 15.84).mean(axis=0))).ravel()
    if vector.shape != (18,) or not np.isfinite(vector).all():
        raise ValueError("Invalid Rig Extra Trees feature vector")
    return vector


def signed_z(corrected_xyz_g, baseline):
    unit_z = float(baseline["unit_vector"][2])
    if not np.isfinite(unit_z) or abs(unit_z) < .9:
        raise ValueError("Rig Extra Trees needs a mounted baseline with |uZ| >= 0.9")
    return float(np.sign(unit_z) *
                 (float(corrected_xyz_g[2]) - float(baseline["mean_g"][2])))
