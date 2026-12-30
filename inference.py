"""
Shared inference code used by app.py (and tested by train_save.py).

A model "bundle" (models/<dataset>.joblib) holds the fitted SVM, the scaler statistics,
the smoothing settings and a few example spectra. Everything the app needs to turn a raw
spectrum into a prediction lives here, so the app does not depend on preprocess.py.
"""
import io

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

REGIONS = [(0, 495, "blue"), (495, 570, "green"), (570, 680, "yellow-red"),
           (680, 750, "red-edge"), (750, 1e9, "NIR")]


def region(nm):
    for lo, hi, name in REGIONS:
        if lo <= nm < hi:
            return name
    return "NIR"


def smooth(X, window, poly):
    """Same Savitzky-Golay rule as preprocess.py (odd window, <= number of bands)."""
    X = np.atleast_2d(np.asarray(X, float))
    window = min(window, X.shape[1] - (1 - X.shape[1] % 2))
    return savgol_filter(X, window_length=window, polyorder=poly, axis=1)


def to_features(b, spectra, reference=None):
    """Raw spectra -> model input.

    single bundles : smooth, then z-score with the TRAINING mean/scale.
    delta bundles  : smooth, subtract the (smoothed, averaged) day-0 reference spectrum,
                     then divide by the training scale (same as the training pipeline).
    Returns (features, smoothed spectra, smoothed reference or None).
    """
    Xs = smooth(spectra, b["sg_window"], b["sg_poly"])
    if b["kind"] == "delta":
        if reference is None:
            raise ValueError("This model needs a day-0 reference spectrum.")
        ref = smooth(reference, b["sg_window"], b["sg_poly"]).mean(axis=0)
        return ((Xs - ref) / b["scale"])[:, band_idx(b)], Xs, ref
    return ((Xs - b["mean"]) / b["scale"])[:, band_idx(b)], Xs, None


def band_idx(b):
    """Indices of the bands the model uses (all bands for older bundles)."""
    idx = b.get("band_idx")
    return np.arange(len(b["mean"])) if idx is None else np.asarray(idx)


def predict_proba(b, z):
    return b["clf"].predict_proba(z)


def occlusion_importance(b, z, k, frac=0.06):
    """Per-band contribution to class k for ONE sample (z has shape (1, n_bands)).

    A window of bands is set to 0 (the training mean, or 'no change since day 0' for the
    water model) and the drop in the class probability is recorded. Positive values mean
    the bands support class k. Model-agnostic, so it works for the SVM.
    """
    F = z.shape[1]
    w = max(3, int(round(F * frac)))
    step = max(1, w // 2)
    starts = list(range(0, F - w + 1, step))
    if starts[-1] != F - w:
        starts.append(F - w)
    Z = np.repeat(z, len(starts), axis=0)
    for i, s in enumerate(starts):
        Z[i, s:s + w] = 0.0
    base = b["clf"].predict_proba(z)[0, k]
    drops = base - b["clf"].predict_proba(Z)[:, k]
    imp = np.zeros(F)
    cnt = np.zeros(F)
    for s, dp in zip(starts, drops):
        imp[s:s + w] += dp
        cnt[s:s + w] += 1
    return imp / np.maximum(cnt, 1)


def top_bands(imp, n=5, min_gap_frac=0.04):
    """Indices of the n most supportive bands, skipping near-duplicates."""
    gap = max(2, int(round(len(imp) * min_gap_frac)))
    chosen = []
    for i in np.argsort(imp)[::-1]:
        if imp[i] <= 0:
            break
        if all(abs(i - j) >= gap for j in chosen):
            chosen.append(int(i))
        if len(chosen) == n:
            break
    return chosen


def read_spectra(content, b):
    """Read an uploaded CSV (bytes) into an array (n_spectra, n_bands) on the model's bands.

    Accepted layouts:
      - header = wavelengths in nm (any grid covering the model's range): resampled onto
        the model's wavelengths by linear interpolation (datasets with a wavelength axis).
      - header = text or none: one spectrum per row, exactly n_bands numeric columns
        (or one column with n_bands rows).
    """
    F = len(b["mean"])
    wl = b.get("wl")
    df = pd.read_csv(io.BytesIO(content))
    if {"pri", "osavi"} <= {str(c).lower() for c in df.columns}:
        raise ValueError("This looks like a vegetation-index file (PRI, TCARI, ...), not a spectrum. "
                         "Upload a file with one reflectance value per band (see the demo_csv folder "
                         "made by export_demo_csvs.py, or use the 'Download this example' button).")
    hdr = pd.to_numeric(pd.Index(df.columns), errors="coerce")
    arr = None
    if not np.isnan(hdr).any():
        c = np.asarray(hdr, float)
        looks_like_wl = wl is not None and len(c) >= 20 and np.all(np.diff(c) > 0) \
            and c.min() >= 300 and c.max() <= 3000
        if looks_like_wl:
            if c.min() > wl.min() + 5 or c.max() < wl.max() - 5:
                raise ValueError(f"Your wavelengths cover {c.min():.0f}-{c.max():.0f} nm, "
                                 f"but this model needs {wl.min():.0f}-{wl.max():.0f} nm.")
            vals = df.to_numpy(float)
            arr = np.vstack([np.interp(wl, c, row) for row in vals])
        else:  # numeric first row was mistaken for a header: no header in this file
            df = pd.read_csv(io.BytesIO(content), header=None)
    if arr is None:
        num = df.select_dtypes(include=[np.number])
        arr = num.to_numpy(float)
        if arr.shape[1] == 1 and arr.shape[0] == F:
            arr = arr.T
        if arr.shape[1] != F:
            raise ValueError(f"Expected {F} numeric columns (one per band) but found "
                             f"{arr.shape[1]}. Use a header of wavelengths in nm if your "
                             f"band grid is different.")
    if not np.isfinite(arr).all():
        raise ValueError("The file contains missing or non-numeric values.")
    return arr


def example_csv(b, spectrum):
    """A one-row CSV in the accepted format, for the 'download example' button."""
    F = len(spectrum)
    cols = [f"{w:.3f}" for w in b["wl"]] if b.get("wl") is not None \
        else [f"band_{i + 1}" for i in range(F)]
    return pd.DataFrame([spectrum], columns=cols).to_csv(index=False).encode()
