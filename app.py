"""Demo page. Run with: streamlit run app.py"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from turbine.predict import Predictor  # noqa: E402

st.set_page_config(page_title="Wind turbine generator failure", layout="centered")
st.title("Which turbines should be inspected first?")
st.write("Upload sensor readings, one row per turbine. The model scores each row and marks the ones worth an inspection.")
st.caption("Coursework demo. It is not a maintenance tool.")


@st.cache_resource
def load() -> Predictor:
    return Predictor()


upload = st.file_uploader("CSV with columns V1 to V40", type="csv")
if upload is None:
    st.info("No file yet, so this shows made-up readings.")
rows = pd.read_csv(upload if upload is not None else ROOT / "examples" / "made_up_readings.csv")
try:
    model = load()
    results = model(rows)
except ValueError as error:
    st.error(str(error))
    st.stop()

st.metric("Rows to inspect", f"{int(results['inspect'].sum())} of {len(results)}")
st.dataframe(
    results.sort_values("failure_score", ascending=False),
    column_config={
        "failure_score": st.column_config.ProgressColumn("Failure score", min_value=0.0, max_value=1.0, format="%.2f"),
        "inspect": "Inspect",
    },
)
st.caption(f"A row is marked when its score is {model.threshold:.2f} or higher.")
