import joblib
import pandas as pd
import streamlit as st

THRESHOLD = 0.4
FEATURES = ["koi_period", "koi_depth", "koi_duration", "koi_prad",
            "koi_model_snr", "koi_impact", "koi_steff", "koi_srad"]

st.set_page_config(page_title="Duo Nova Planet Finder")

URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,koi_disposition,"
       "koi_period,koi_depth,koi_duration,koi_prad,koi_model_snr,koi_impact,koi_steff,koi_srad"
       "+from+cumulative&format=csv")


@st.cache_resource
def load_model():
    try:
        return joblib.load("model.joblib")
    except FileNotFoundError:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        df = pd.read_csv(URL)
        df = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
        y = (df["koi_disposition"] == "CONFIRMED").astype(int)
        m = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                 random_state=42))
        return m.fit(df[FEATURES], y)


model = load_model()

st.title("Duo Nova Planet Finder")
st.write("Enter the measurements of a signal. The model says whether it is "
         "likely a planet or a false alarm, and how confident it is.")
st.caption("A prediction is a clue for astronomers to check, not a confirmation.")

tab_one, tab_many = st.tabs(["One signal", "Many signals (CSV)"])

with tab_one:
    left, right = st.columns(2)
    with left:
        period = st.number_input("Orbit time (days)", min_value=0.0, value=10.0)
        depth = st.number_input("Dip depth (ppm)", min_value=0.0, value=500.0)
        duration = st.number_input("Dip length (hours)", min_value=0.0, value=3.0)
        prad = st.number_input("Planet size (Earth radii)", min_value=0.0, value=2.0)
    with right:
        snr = st.number_input("Signal strength (SNR)", min_value=0.0, value=20.0)
        impact = st.number_input("Crossing path (0 = through the centre)", min_value=0.0, value=0.5)
        steff = st.number_input("Star temperature (K)", min_value=0.0, value=5700.0)
        srad = st.number_input("Star size (Sun radii)", min_value=0.0, value=1.0)

    if st.button("Predict"):
        row = pd.DataFrame([[period, depth, duration, prad, snr, impact, steff, srad]],
                           columns=FEATURES)
        p = float(model.predict_proba(row)[0, 1])
        st.metric("Planet confidence", f"{p * 100:.0f}%")
        st.progress(p)
        if p >= THRESHOLD:
            st.success("Verdict: likely a planet")
        else:
            st.warning("Verdict: likely a false alarm")
        st.caption(f"The model says planet when confidence is at least {THRESHOLD}.")

with tab_many:
    st.write("Upload a CSV with these columns: " + ", ".join(FEATURES))
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            data["planet_confidence_%"] = (model.predict_proba(data[FEATURES])[:, 1] * 100).round(1)
            data["model_says"] = ["Planet" if c >= THRESHOLD * 100 else "False alarm"
                                  for c in data["planet_confidence_%"]]
            data = data.sort_values("planet_confidence_%", ascending=False)
            st.dataframe(data)
            st.download_button("Download results", data.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")

with st.expander("What the model relies on"):
    imp = pd.DataFrame({"importance": model[-1].feature_importances_}, index=FEATURES)
    st.bar_chart(imp.sort_values("importance"))
