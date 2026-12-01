# Setup and original-field visualization

## Environment

Use Python 3.10 or newer. Streamlit powers the local app; Plotly figures are rendered with Plotly.js from Plotly's official CDN, so browser network access is required for interactive charts. `pytest` is used for the test suite.

From the project root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Interactive app

From the project root, launch the Streamlit app with:

```sh
.venv/bin/python -m streamlit run app.py
```

The sidebar includes Overview, Sampling Comparison, Adaptive Sampling Explorer, Error Analysis and Experimental Results. The input selector includes the supplied NOAA snapshot and the explicitly labeled synthetic smoke fixture. Comparison and explorer controls build only the selected representation. Analysis/results views read saved representations, manifests and CSVs; they do not rerun the experiment matrix or modify saved results.

To export the full original field:

```sh
python -m src.visualization --input data/raw/ovation_aurora_latest.json --output results/baseline/original_field.html
```

Open `results/baseline/original_field.html` in a browser with internet access. The HTML contains the full Plotly figure data and loads Plotly.js at view time from `https://cdn.plot.ly/plotly-latest.min.js`.

The original-field HTML export command works independently of the app. The generated HTML stores the figure data and loads Plotly.js from the CDN when opened.
