# World Happiness Report

## About Dataset

The **World Happiness Report** dataset (`2015.csv` – `2019.csv`) ranks countries globally by self-reported life satisfaction (`Score`) alongside economic output (`GDP per capita`), `Social support`, `Healthy life expectancy`, `Freedom to make life choices`, `Generosity`, and `Perceptions of corruption`.

It is widely used for exploratory analysis, correlation vs. causation discussions, and standardized multiple linear regression to quantify which socio-economic factors explain national happiness best.

## Dataset Features

- **Overall rank:** Country happiness rank for the year.
- **Country or region:** Country or territory name.
- **Score:** National average happiness score (0–10 scale).
- **GDP per capita:** Economic production contribution.
- **Social support:** Perceived family/community support.
- **Healthy life expectancy:** Physical health and longevity contribution.
- **Freedom to make life choices:** Perceived personal freedom.
- **Generosity / Perceptions of corruption:** Civic trust and giving indicators.

## Potential Applications

- Socio-Economic Exploratory Data Analysis
- Correlation vs. Causation Studies
- Standardized Multiple Linear Regression (`StandardScaler` + `LinearRegression`)
- Multi-Year Country Benchmarking (`2015–2019`)
- Interactive Policy Simulation in Streamlit

## Learning Objectives

- Compare national happiness against GDP, health, social support, and freedom.
- Fit a standardized regression model (`Xtrain, Xtest, ytrain, ytest`) to rank predictor importance.
- Distinguish simple pairwise correlation from independent regression weights and causal proof.

## Dataset Characteristics

- Number of Records: **156** countries per year (`2015–2019`, 5 CSV files)
- Number of Features: **9** (2019 schema)
- File Format: **CSV**
- Data Type: Structured Cross-Sectional & Panel Data
- Domain: Economics and Well-Being Analytics

This dataset is ideal for learners practicing regression interpretation and understanding why correlation does not imply causation.

## Live App

[World Happiness Report (Streamlit)](https://worldhappinessreport-4jombgipnoyg8khwvatf8a.streamlit.app)
