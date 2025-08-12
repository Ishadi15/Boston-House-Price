# app.py
import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Base paths
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "boston_house_prices_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

st.set_page_config(page_title="House Price Predictor", layout="wide")

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

def safe_load_metrics(path):
    try:
        with open(path, "r") as fh:
            return json.load(fh)
    except Exception:
        return None

# Load resources
st.title("House Price Predictor — Streamlit demo")
st.markdown("Explore dataset, visualise, and use the trained model to predict house price.")

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found at {DATA_PATH}. Please place your CSV at that path.")
    st.stop()

df = load_data(DATA_PATH)
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        st.warning(f"Model found but failed to load: {e}")
else:
    st.warning("Trained model (model.pkl) not found. Run training notebook to create it.")

metrics = safe_load_metrics(METRICS_PATH)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Data Explorer", "Visualisations", "Model Prediction", "Model Performance", "About"])

if page == "Home":
    st.header("Home")
    st.write("Dataset shape:", df.shape)
    st.write("Columns:", list(df.columns))
    st.write("Preview:")
    st.dataframe(df.head(10))

elif page == "Data Explorer":
    st.header("Data Explorer")
    st.write("Data types:")
    st.write(df.dtypes)
    st.write("Summary statistics:")
    st.write(df.describe().T)
    st.subheader("Interactive filtering")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.info("No numeric columns in dataset.")
    else:
        col = st.selectbox("Choose numeric column", numeric_cols)
        vmin = float(df[col].min())
        vmax = float(df[col].max())
        vrange = st.slider("Range", min_value=vmin, max_value=vmax, value=(vmin, vmax))
        filtered = df[(df[col] >= vrange[0]) & (df[col] <= vrange[1])]
        st.write(f"Filtered rows: {filtered.shape[0]}")
        st.dataframe(filtered.head(200))

elif page == "Visualisations":
    st.header("Visualisations")
    # target detection (same heuristic as training)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.warning("No numeric columns available for plotting.")
    else:
        target = numeric_cols[-1]  # assume last numeric is target (consistent with training)
        st.subheader(f"Distribution of target: {target}")
        fig = px.histogram(df, x=target, nbins=30)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Scatter: RM (if present) vs target")
        if "RM" in df.columns:
            fig2 = px.scatter(df, x="RM", y=target, trendline="ols")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Column 'RM' not present in dataset.")

        st.subheader("Top correlations heatmap")
        corr = df.corr()
        top = corr[target].abs().sort_values(ascending=False).head(10).index.tolist()
        fig3, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(df[top].corr(), annot=True, fmt=".2f", ax=ax)
        st.pyplot(fig3)

elif page == "Model Prediction":
    st.header("Model Prediction")
    if model is None:
        st.warning("Model is not loaded — cannot make predictions. Train model and place model.pkl in project root.")
    else:
        st.write("Enter feature values. Fields are auto-generated from the dataset's columns (excluding detected target).")
        # Build input form
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target = numeric_cols[-1] if numeric_cols else None
        input_cols = [c for c in df.columns if c != target]
        # split numeric & categorical
        numeric_inputs = [c for c in input_cols if pd.api.types.is_numeric_dtype(df[c])]
        categorical_inputs = [c for c in input_cols if not pd.api.types.is_numeric_dtype(df[c])]

        with st.form("predict_form"):
            st.markdown("### Numeric features")
            values = {}
            for col in numeric_inputs:
                lo, hi = float(df[col].min()), float(df[col].max())
                default = float(df[col].median())
                values[col] = st.number_input(col, min_value=lo, max_value=hi, value=default, format="%.4f")
            if categorical_inputs:
                st.markdown("### Categorical features")
                for col in categorical_inputs:
                    opts = df[col].dropna().unique().tolist()
                    opts = sorted([str(o) for o in opts])
                    default = opts[0] if opts else ""
                    values[col] = st.selectbox(col, options=opts, index=0 if opts else 0)
            submit = st.form_submit_button("Predict")

        if submit:
            try:
                input_df = pd.DataFrame([values])
                # Ensure columns order matches training input (safe if training used original df columns minus target)
                pred = model.predict(input_df)[0]
                st.success(f"Predicted value: {pred:.2f}")

                # approximate uncertainty: if forest-like model with estimators_
                try:
                    # dig into final estimator
                    final_estimator = None
                    if hasattr(model, "named_steps"):
                        # pipeline -> get last step named 'model' or last
                        if 'model' in model.named_steps:
                            final_estimator = model.named_steps['model']
                        else:
                            final_estimator = list(model.named_steps.values())[-1]
                    else:
                        final_estimator = model

                    if hasattr(final_estimator, "estimators_"):
                        # RandomForest: get predictions from each tree
                        all_preds = np.vstack([est.predict(model.named_steps['preprocessor'].transform(input_df)) if hasattr(model.named_steps['preprocessor'], 'transform') else est.predict(input_df) for est in final_estimator.estimators_])
                        # However, above approach may not always work for all pipeline types -> fallback:
                        try:
                            per_tree_preds = np.array([est.predict(input_df if not hasattr(model.named_steps['preprocessor'],'transform') else model.named_steps['preprocessor'].transform(input_df)) for est in final_estimator.estimators_])
                            std = per_tree_preds.std(axis=0)[0]
                        except Exception:
                            # safer fallback: predict on several bootstrap subsets -> skip
                            std = None

                        if std is not None:
                            st.info(f"Approx. prediction std (across trees): {std:.2f}")
                except Exception:
                    pass

            except Exception as e:
                st.error(f"Prediction failed: {e}")

elif page == "Model Performance":
    st.header("Model Performance")
    if metrics is None:
        st.info("No metrics.json found. Run training notebook to generate metrics.")
    else:
        st.subheader("Cross-validation results (RMSE mean ± std)")
        st.code(json.dumps(metrics.get('cv', {}), indent=2))
        st.subheader("Test set results")
        st.code(json.dumps(metrics.get('test', {}), indent=2))
        st.markdown(f"**Best model selected:** {metrics.get('best_model', 'N/A')}")

        # Optionally show a quick scatter of predicted vs actual if you have test data stored - not mandatory.

elif page == "About":
    st.header("About")
    st.markdown("""
    This app was created to meet the ML deployment assignment:
    - EDA + visualisations
    - Train and compare multiple models
    - Save best model and deploy with Streamlit
    """)
    st.markdown("**How to use**: run the training notebook to create `model.pkl` and `metrics.json`, then run this app with `streamlit run app.py`.")
