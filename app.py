"""Streamlit Explorer & Regression Driver Analysis for the World Happiness Report."""

import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(page_title="World Happiness Report", layout="wide")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv("cleaned_happiness_2019.csv"), pd.read_csv("cleaned_happiness_multiyear.csv")


@st.cache_resource
def load_bundle() -> dict:
    try:
        with open("happiness_model.pkl", "rb") as f:
            b = pickle.load(f)
        if b.get("sklearn_version") == sklearn.__version__:
            return b
    except Exception:
        pass

    df_local = pd.read_csv("cleaned_happiness_2019.csv")
    factors_local = [
        "GDP per capita", "Social support", "Healthy life expectancy",
        "Freedom to make life choices", "Generosity", "Perceptions of corruption",
    ]
    Xtrain, Xtest, ytrain, ytest = train_test_split(df_local[factors_local], df_local["Score"], test_size=0.3, random_state=42)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    pipe.fit(Xtrain, ytrain)
    ypred = pipe.predict(Xtest)
    coefs = pipe.named_steps["model"].coef_
    weights = pd.DataFrame({
        "Factor": factors_local,
        "Standardized Coefficient": [round(float(c), 4) for c in coefs],
        "Absolute Impact": [round(abs(float(c)), 4) for c in coefs],
        "Correlation with Score": [round(float(df_local[f].corr(df_local["Score"])), 4) for f in factors_local],
    }).sort_values("Absolute Impact", ascending=False).reset_index(drop=True)
    return {
        "pipeline": pipe,
        "features": factors_local,
        "mae": round(float(mean_absolute_error(ytest, ypred)), 4),
        "r2": round(float(r2_score(ytest, ypred)), 4),
        "weights": weights.to_dict(orient="records"),
    }


df_2019, df_multi = load_data()
bundle = load_bundle()
pipeline = bundle["pipeline"]
factors = bundle["features"]
weights_df = pd.DataFrame(bundle["weights"])

with st.sidebar:
    st.title("World Happiness Report")
    st.write(
        "Compare national happiness scores against GDP, health, social support, freedom, "
        "generosity, and corruption, and inspect standardized regression weights."
    )
    x_factor = st.selectbox("Explore Factor vs. Happiness", options=factors, index=0)
    countries = st.multiselect(
        "Compare Country Trends (2015-2019)",
        options=sorted(df_multi["Country"].unique()),
        default=["Finland", "Denmark", "United States", "India", "Japan"],
    )
    st.info(f"Linear Regression Test R2: {bundle['r2']:.3f} | MAE: {bundle['mae']:.3f}")

st.title("World Happiness Drivers & Regression Explorer")
st.write(
    "Standardizing all factors before regression reveals which variable carries the strongest "
    "independent weight, while remembering that correlation does not prove causation."
)

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"Happiness Score vs. {x_factor} (2019)")
    fig1, ax1 = plt.subplots(figsize=(6.5, 4.5))
    sns.regplot(data=df_2019, x=x_factor, y="Score", ax=ax1, scatter_kws={"alpha": 0.75})
    ax1.grid(alpha=0.3)
    st.pyplot(fig1)
    plt.close(fig1)

with col2:
    st.subheader("Standardized Regression Weights vs. Correlation")
    st.dataframe(weights_df, use_container_width=True, hide_index=True)
    st.bar_chart(weights_df.set_index("Factor")["Standardized Coefficient"])

if countries:
    st.subheader("Happiness Score Trajectory (2015 - 2019)")
    trend = df_multi[df_multi["Country"].isin(countries)].pivot_table(
        index="Year", columns="Country", values="Score"
    )
    st.line_chart(trend)

st.divider()
st.subheader("What-If Happiness Score Estimator")
with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        gdp = st.slider("GDP per capita", 0.0, 2.0, float(df_2019["GDP per capita"].median()), 0.05)
        support = st.slider("Social support", 0.0, 2.0, float(df_2019["Social support"].median()), 0.05)
    with c2:
        health = st.slider("Healthy life expectancy", 0.0, 1.5, float(df_2019["Healthy life expectancy"].median()), 0.05)
        freedom = st.slider("Freedom to make life choices", 0.0, 1.0, float(df_2019["Freedom to make life choices"].median()), 0.05)
    with c3:
        gen = st.slider("Generosity", 0.0, 1.0, float(df_2019["Generosity"].median()), 0.02)
        corr = st.slider("Perceptions of corruption", 0.0, 1.0, float(df_2019["Perceptions of corruption"].median()), 0.02)

if st.button("Estimate Happiness Score", type="primary"):
    sample = pd.DataFrame(
        [
            {
                "GDP per capita": gdp,
                "Social support": support,
                "Healthy life expectancy": health,
                "Freedom to make life choices": freedom,
                "Generosity": gen,
                "Perceptions of corruption": corr,
            }
        ],
        columns=factors,
    )
    score_pred = float(pipeline.predict(sample)[0])
    st.success(f"Estimated Happiness Score: {score_pred:.2f} / 10")
