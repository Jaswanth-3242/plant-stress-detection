"""
Streamlit demo: plant stress detection from reflectance spectra.

Run:  streamlit run app.py        (after train_save.py has created models/*.joblib)
"""
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import inference as inf  # noqa: E402

st.set_page_config(page_title="Plant stress detection from spectra", page_icon="🌿", layout="wide")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SHADE = {"blue": "#cfe2ff", "green": "#d5f0d5", "yellow-red": "#fde2cf",
         "red-edge": "#f6cfcf", "NIR": "#e5e5e5"}


@st.cache_resource
def load_bundles():
    out = {}
    if os.path.isdir(MODEL_DIR):
        for f in sorted(os.listdir(MODEL_DIR)):
            if f.endswith(".joblib"):
                b = joblib.load(os.path.join(MODEL_DIR, f))
                out[b["name"]] = b
    return out


def shade_regions(ax, wl):
    for lo, hi, name in inf.REGIONS:
        ax.axvspan(max(lo, wl.min()), min(hi, wl.max()), color=SHADE[name], alpha=.5, lw=0)


def axis_for(b, F):
    if b["wl"] is not None:
        return np.asarray(b["wl"], float), "wavelength (nm)"
    return np.arange(1, F + 1), "band number"


bundles = load_bundles()
st.title("🌿 Plant stress detection from spectra")
st.caption("Final-year project: machine learning on hyperspectral / multispectral reflectance. "
           "Research prototype, not a certified diagnostic tool.")

if not bundles:
    st.error("No trained models found. Run `python3 train_save.py` first, then restart the app.")
    st.stop()

order = [n for n in ("water", "nitrogen", "wilt") if n in bundles]
name = st.sidebar.selectbox("Stress type", order, format_func=lambda n: bundles[n]["title"])
b = bundles[name]
st.sidebar.markdown("**About this model**")
st.sidebar.write(b["notes"])
st.sidebar.markdown("**Test set** (same split as the report)")
st.sidebar.write(f"accuracy {b['metrics']['test_accuracy']:.2f} | macro-F1 "
                 f"{b['metrics']['test_macro_f1']:.2f} | n={b['metrics']['n_test']}")
THR = float(b.get("threshold", 0.6))
BIDX = inf.band_idx(b)
if b.get("binary_threshold") is not None:
    m_ = b["metrics"]
    st.sidebar.markdown("**Healthy vs diseased (test set)**")
    st.sidebar.write(f"accuracy {m_['binary_accuracy']:.2f} | early infections (level 1) caught "
                     f"{m_['level1_caught']} | diseased caught {m_['diseased_caught']} | "
                     f"healthy correct {m_['healthy_correct']} | threshold {b['binary_threshold']:.2f}")
st.sidebar.markdown("**Bands and confidence threshold**")
_x_all = np.asarray(b["wl"], float) if b["wl"] is not None else np.arange(1, len(b["mean"]) + 1)
_unit = "nm" if b["wl"] is not None else "(band no.)"
st.sidebar.write(f"Bands used: {b.get('band_set', 'all bands')} - {len(BIDX)} bands, "
                 f"{_x_all[BIDX].min():.0f}-{_x_all[BIDX].max():.0f} {_unit}")
st.sidebar.write(f"Confidence threshold: {THR:.2f} (chosen on training data). "
                 "Below it the result is shown as Uncertain.")
if "share_uncertain" in b["metrics"]:
    st.sidebar.write(f"Test set: {b['metrics']['share_uncertain']:.0%} uncertain; accuracy of the "
                     f"confident ones {b['metrics']['accuracy_confident']:.2f}")

F = len(b["mean"])
st.subheader(b["title"])
if b["kind"] == "delta":
    st.info("This model detects **change since the start of the experiment**. It needs a day-0 "
            "reference scan of the same plants (average several spectra) plus the spectrum to test.")

spectrum, reference, source_note = None, None, ""
mode = st.radio("Input", ["Use an example spectrum", "Upload a CSV"], horizontal=True)

if mode == "Use an example spectrum":
    if not b["samples"]:
        st.warning("No example spectra were saved for this model.")
        st.stop()
    descs = [s["desc"] for s in b["samples"]]
    pick = st.selectbox("Example", descs)
    s = b["samples"][descs.index(pick)]
    spectrum = np.asarray(s["spectrum"], float)[None, :]
    reference = None if s["reference"] is None else np.asarray(s["reference"], float)[None, :]
    st.download_button("Download this example as CSV", inf.example_csv(b, s["spectrum"]),
                       file_name=f"{name}_example.csv", mime="text/csv")
else:
    st.caption("CSV with one spectrum per row. Either a header of wavelengths in nm "
               "(resampled automatically) or exactly "
               f"{F} numeric columns, one per band.")
    f1 = st.file_uploader("Spectrum to test" if b["kind"] == "delta" else "Spectrum CSV", type="csv")
    f0 = None
    if b["kind"] == "delta":
        f0 = st.file_uploader("Day-0 reference CSV (several rows are averaged)", type="csv")
    try:
        if f1 is not None and (b["kind"] != "delta" or f0 is not None):
            arr = inf.read_spectra(f1.getvalue(), b)
            row = 0
            if len(arr) > 1:
                if st.checkbox(f"Average all {len(arr)} rows (several scans of the same plant or tray "
                               "- usually raises confidence)", value=False):
                    spectrum = arr.mean(axis=0, keepdims=True)
                else:
                    row = int(st.number_input(f"File has {len(arr)} spectra - which row?",
                                              1, len(arr), 1)) - 1
            if spectrum is None:
                spectrum = arr[row:row + 1]
            if f0 is not None:
                reference = inf.read_spectra(f0.getvalue(), b)
    except ValueError as e:
        st.error(str(e))
        st.stop()

if spectrum is None:
    st.stop()

z, Xs, ref = inf.to_features(b, spectrum, reference)
proba = inf.predict_proba(b, z)[0]
k = int(np.argmax(proba))
conf = float(proba[k])

BTHR = b.get("binary_threshold")
c1, c2 = st.columns([1, 2])
with c1:
    if BTHR is not None:   # wilt: healthy vs diseased first, severity second
        p_dis = float(proba[1:].sum())
        bconf = max(p_dis, 1 - p_dis)
        if bconf < BTHR:
            st.metric("Result", "Uncertain")
            st.metric("Confidence", f"{bconf:.0%}", help=f"below the threshold of {BTHR:.0%}")
            st.warning("Cannot decide between healthy and diseased. Re-scan the leaf.")
        elif p_dis >= 0.5:
            st.metric("Result", "Diseased")
            st.metric("Confidence", f"{p_dis:.0%}")
            kd = 1 + int(np.argmax(proba[1:]))
            if kd == 1:
                st.error("Possible EARLY infection: no visible wilting expected yet.")
            st.write("**Advisory:** " + b["advice"][kd])
        else:
            st.metric("Result", "Healthy")
            st.metric("Confidence", f"{1 - p_dis:.0%}")
            st.write("**Advisory:** " + b["advice"][0])
        st.caption(f"Most likely severity (secondary): {b['display'][k]} ({conf:.0%})"
                   + ("" if conf >= THR else " - exact level uncertain"))
    elif conf >= THR:
        st.metric("Prediction", b["display"][k])
        st.metric("Confidence", f"{conf:.0%}")
        st.write("**Advisory:** " + b["advice"][k])
    else:
        st.metric("Prediction", "Uncertain")
        st.metric("Confidence", f"{conf:.0%}", help=f"below the threshold of {THR:.0%}")
        st.warning(f"Confidence is below the threshold ({THR:.0%}), so no class is reported. "
                   f"Leaning towards: {b['display'][k]}. Re-scan, or average several scans "
                   "of the same plant.")
        if b["kind"] == "delta":
            st.caption("For water this is expected in the first day or two of stress.")
with c2:
    st.bar_chart(pd.DataFrame({"probability": proba}, index=b["display"]))

x, xlabel = axis_for(b, F)
xi = x[BIDX]
imp = inf.occlusion_importance(b, z, k)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
if b["wl"] is not None:
    for a in ax:
        shade_regions(a, x)
if b["kind"] == "delta":
    ax[0].plot(x, (Xs - ref)[0], color="k")
    ax[0].axhline(0, color="grey", lw=.8)
    ax[0].set_ylabel("reflectance change vs day-0 reference")
else:
    ax[0].plot(x, Xs[0], color="k")
    ax[0].set_ylabel("reflectance (smoothed)")
ax[0].set_title("Input spectrum")
if len(BIDX) < F:
    ax[0].axvspan(xi.min(), xi.max(), color="gold", alpha=.25, label="bands used by the model")
    ax[0].legend(fontsize=8)
    ax[1].set_xlim(x.min(), x.max())
ax[1].fill_between(xi, 0, imp, where=imp >= 0, color="tab:green", alpha=.8, label="supports prediction")
ax[1].fill_between(xi, 0, imp, where=imp < 0, color="tab:red", alpha=.8, label="argues against")
ax[1].set_ylabel("change in class probability")
ax[1].set_title(f"Which bands drive this prediction: '{b['display'][k]}'")
ax[1].legend(fontsize=8)
for a in ax:
    a.set_xlabel(xlabel)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

tb = inf.top_bands(imp)
if tb:
    rows = []
    for i in tb:
        r = {"wavelength (nm)" if b["wl"] is not None else "band": round(float(xi[i]), 1),
             "effect on probability": round(float(imp[i]), 3)}
        if b["wl"] is not None:
            r["region"] = inf.region(float(xi[i]))
        rows.append(r)
    st.write("**Top supporting bands**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("Band contributions come from masking windows of bands and measuring the drop in the "
           "predicted probability, so they describe this model, not plant biology directly.")

DATA_SOURCES = {
    "water": "Example spectra: Garcia Martinez et al. (2025), Zenodo, doi:10.5281/zenodo.15915150, CC BY 4.0.",
    "wilt": "Example spectra: Wang (2023), Mendeley Data, doi:10.17632/tb4yk4x5nw.1, CC BY 4.0.",
    "nitrogen": "Example spectra: Cerasola et al. (2025), University of Bologna, "
                "doi:10.6092/unibo/amsacta/8215, CC BY-NC 4.0 (non-commercial use only).",
}
st.caption(DATA_SOURCES.get(name, "") + " Spectra were trimmed and selected for this demo.")

with st.expander("Limitations of this model"):
    for t in b["limits"]:
        st.write("- " + t)
