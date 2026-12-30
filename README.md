# Early Plant Stress Detection from Reflectance Spectra

Final-year B.Tech CSE project (VVIT). A Streamlit demo that detects drought, nitrogen
deficiency and bacterial wilt in tomato from reflectance spectra, using SVM classifiers.

**Research prototype, not a certified diagnostic tool.**

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Held-out test results

- Nitrogen status: accuracy 0.95, macro-F1 0.95 (n=19)
- Water stress (drought): accuracy 0.84, macro-F1 0.84 (n=2801)
- Bacterial wilt (early disease identification): healthy vs diseased accuracy 0.90, level 1 caught 13/14, healthy correct 19/24 (n=59)

- **Drought** compares a scan with a day-0 reference scan of the same tray.
- **Wilt** reports healthy vs diseased; level 1 means infected without visible wilting.
- **Nitrogen** detection was reliable only from the third of five sampling dates.
  Cross-validated macro-F1 over all 78 spectra was 0.82, which is more reliable than
  the 19-sample test score above.
- Below a confidence threshold the app answers "Uncertain".

## Limitations

- Small, single-experiment datasets. Drought training used one tray per class.
- Each model works only on spectra from the same sensor and processing as its dataset.
- Not validated in the field.

## Data sources

- Drought: Garcia Martinez et al. (2025), Zenodo, doi:10.5281/zenodo.15915150 (CC BY 4.0)
- Wilt: Wang (2023), Mendeley Data, doi:10.17632/tb4yk4x5nw.1 (CC BY 4.0)
- Nitrogen: Cerasola et al. (2025), University of Bologna, doi:10.6092/unibo/amsacta/8215
  (CC BY-NC 4.0, non-commercial use only)

The saved models contain a few example spectra from these datasets, trimmed and selected.
