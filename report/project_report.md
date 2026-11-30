# Beyond Linear Regression: Exploring Generalized Linear Models (GLMs) and Generalized Additive Models (GAMs) Through Electricity Demand Modelling

*Academic term project report.* All numbers in this report are produced by the notebooks in `notebooks/` and are stored in `outputs/metrics/` and `outputs/tables/`. Figures referenced as `plots/…` are in `outputs/plots/`.

---

## 1. Abstract

See `report/abstract.md` (reproduced here in brief). Using 3,897 days of electricity supplied in West Bengal (2013–2024) and state-averaged weather, we show that the commonly assumed U-shaped temperature–demand relationship does not hold; the response is a threshold ("hockey stick") with no heating branch. A log link improves on the identity link more than a Gamma family improves on a Gaussian one. A GAM recovers the threshold shape without it being specified and outperforms OLS on both held-out periods. XGBoost achieves the lowest test error, but not distinguishably so, and its SHAP temperature dependence closely tracks the GAM smooth (r = 0.99). The dominant source of test error is extrapolating growth, not modelling weather.

## 2. Introduction

Electricity system operators need to know how much of daily consumption is driven by weather, because weather sets the peaks that generation and networks must meet, and because warming will shift those peaks. The textbook tool — linear regression — encodes three strong assumptions: (i) the mean of the response is a linear function of the predictors; (ii) the error variance is constant; and (iii) errors are independent. Weather–demand data typically violate all three: the temperature effect is non-linear, variability grows with the level of demand, and consecutive days are correlated.

Two families of models relax the first two assumptions while remaining interpretable:

* **Generalized Linear Models (GLMs)** keep a linear predictor but connect it to the mean through a **link function** and let the variance depend on the mean through an exponential-family **distribution** (Nelder & Wedderburn, 1972; McCullagh & Nelder, 1989).
* **Generalized Additive Models (GAMs)** replace each linear term with a **smooth function** estimated from the data (Hastie & Tibshirani, 1986; Wood, 2017).

A flexible machine-learning model (XGBoost; Chen & Guestrin, 2016) explained with SHAP (Lundberg & Lee, 2017) provides an independent benchmark: if it learns the same relationships, the interpretable models are not missing much.

A common illustration of why GAMs matter is a "U-shaped" response — high demand in cold weather (heating) and hot weather (cooling). A key aim of this project was to **test, not assume**, whether that shape exists in the data.

## 3. Research objectives

1. Determine the actual shape of the relationship between temperature and electricity supplied in West Bengal.
2. Show how the choice of response distribution and link function changes a regression model's fit, predictions and coefficient interpretation.
3. Show how a GAM captures non-linear effects, and how the smoothing parameter controls complexity.
4. Test whether XGBoost, analysed with SHAP, learns a temperature relationship similar to the GAM's.
5. Compare all models on identical, chronologically held-out periods, and judge accuracy against interpretability and assumptions.

## 4. Dataset

**Source.** Hunt, K. M. R., & Bloomfield, H. C. *Daily electricity demand data for Indian states (2014–2024)*. Zenodo. doi:10.5281/zenodo.14983362. Licence CC BY 4.0. The dataset accompanies Hunt & Bloomfield (2025). Two files were used, supplied locally (not re-downloaded):

| File | Content | Format | Rows | Period |
|---|---|---|---|---|
| `corrected_daily_energy_met_MU.csv` | Daily energy met per state, MU | Wide: one column per state; date `M/D/YYYY` | 3,955 | 1 Jan 2013 – 28 Apr 2024 |
| `West_Bengal.csv` | Daily min/mean/max of 7 weather variables, state-averaged | Long; ISO dates | 16,554 | 1 Jan 1979 – 27 Apr 2024 |

**Target.** `West Bengal` column, renamed `energy_met_MU`: daily electricity **supplied** (energy met) in MU (million kWh = GWh). This is not unconstrained demand: on days of load-shedding or network failure, energy met falls even if demand did not. The clearest examples are cyclone days (§4.2).

**Weather variables and units** (inferred from magnitudes; variable names follow ERA5 conventions, Hersbach et al., 2020):

| Variable | Stored as | Converted to |
|---|---|---|
| 2 m temperature, dew point, UTCI | kelvin | °C |
| Surface solar radiation downwards | J m⁻² per hour (ERA5 accumulation convention) | W m⁻² (÷ 3600) — an assumption |
| Total cloud cover | fraction 0–1 | unchanged |
| 10 m wind u, v | m s⁻¹ | wind speed = magnitude of the daily-mean vector |

### 4.1 Data quality and integration

| Check | Result | Decision |
|---|---|---|
| Duplicate dates (energy) | 55 dates repeated; West Bengal value identical in 49, different in 6 (by 0.7–23.9 MU) | Collapse to the mean value |
| Missing calendar days (energy) | 236 days absent, 94 of them in 2013 | Not imputed (models are row-wise regressions) |
| Missing West Bengal values | 0 | — |
| Duplicate dates (weather) | 0 | — |
| Missing weather | UTCI missing from 29 Jan 2024 (90 days); all variables missing on 27 Apr 2024 | UTCI excluded from models; last days dropped |
| Merge | Inner join on date with `validate="one_to_one"` | 3,900 → 3,899 matched → **3,897** after dropping 2 days with missing weather; 0 duplicated dates after merge |

The processed file is `data/processed/west_bengal_energy_weather.csv` (3,897 rows, 1 Jan 2013 – 25 Apr 2024).

### 4.2 Unusual observations

Days below 0.75 × their 15-day rolling median were flagged (`outputs/tables/data_flagged_outliers.csv`). The deepest dips coincide with landfalling cyclones: 21 May 2020 (Cyclone Amphan; 51.5 MU, 0.44 × the local median), 4 May 2019 (Fani), 26–27 May 2021 (Yaas). They are genuine supply interruptions and were kept; they are a concrete reminder that the target measures supply. The COVID-19 lockdown (25 Mar – 31 May 2020) is encoded as an indicator.

## 5. Methodology

### 5.1 Exploratory analysis and feature selection

EDA (notebook 01) covered distributions, time series, seasonal/weekly cycles, correlations and the temperature response. Because growth dominates the raw series (annual mean 118.8 MU in 2013 → 175.6 MU in 2023), the temperature response was examined after dividing each day by its calendar-year mean (for description only; never a model input).

Feature selection was done on training rows only. With all candidates included, the three temperature statistics had variance inflation factors (VIFs) of 50–300 and dew point ≈ 36. The selected set has all VIFs below 10:

| Feature | Role |
|---|---|
| `temp_mean_C` | daily mean temperature (one temperature statistic only) |
| `dewpoint_depression_C` | T − Td, humidity measure less collinear with T than dew point itself |
| `solar_mean_Wm2` | solar radiation (cloud cover dropped; r ≈ −0.8 with solar) |
| `wind_speed_mean` | wind speed |
| `trend_years` | years since 1 Jan 2013 (growth) |
| `doy_sin`, `doy_cos` (GLMs) / `dayofyear` (GAM, XGBoost) | seasonality |
| `dayofweek` | weekly cycle |
| `lockdown` | COVID-19 lockdown indicator |

All features are known on the day being predicted; no future information is used. No hourly variables exist (daily data).

### 5.2 Evaluation protocol

* **Chronological split** (no shuffling): train 70% (2,728 days, 1 Jan 2013 – 24 Jan 2021), validation 15% (584 days, 25 Jan 2021 – 15 Sep 2022), test 15% (585 days, 16 Sep 2022 – 25 Apr 2024).
* **Validation scores:** models fitted on train, scored on validation. All tuning choices (GAM λ, XGBoost depth and number of trees) use validation only.
* **Test scores:** models re-fitted on train + validation with choices frozen, scored once on test.
* **Metrics:** MAE, RMSE, out-of-sample R², MAPE and mean bias (actual − predicted).
* **Uncertainty of the ranking:** moving-block bootstrap (30-day blocks, 2,000 resamples; Künsch, 1989) of test-period MAE differences.
* **Inference:** because residuals are autocorrelated, coefficient standard errors use Newey–West HAC estimators (14 lags; Newey & West, 1987).

The test-period mean (168.5 MU) is 26% above the training mean (133.3 MU), so every model must extrapolate growth. This was identified before modelling and is the main driver of test error.

## 6. Mathematical foundations

### 6.1 Ordinary least squares

$$Y_i = \beta_0 + \sum_j \beta_j X_{ij} + \varepsilon_i,\qquad \varepsilon_i \overset{iid}{\sim} N(0,\sigma^2)$$

### 6.2 Generalized linear models

A GLM has three components:

1. **Random component:** $Y_i \mid X_i$ follows an exponential-family distribution with mean $\mu_i$ and variance $\phi\,V(\mu_i)$ — Gaussian: $V(\mu)=1$; Gamma: $V(\mu)=\mu^2$ (constant coefficient of variation); Bernoulli: $V(\mu)=\mu(1-\mu)$.
2. **Systematic component:** a linear predictor $\eta_i = \beta_0 + \sum_j \beta_j X_{ij}$.
3. **Link function:** $g(\mu_i) = \eta_i$.

$$g\big(\mathbb{E}[Y\mid X]\big) = \beta_0 + \beta_1X_1 + \dots + \beta_pX_p$$

Parameters are estimated by maximum likelihood via iteratively re-weighted least squares. The **link** shapes the mean function; the **family** determines the variance function and therefore the weight each observation receives. A link transforms the *expected response*; it neither transforms $Y$ itself nor addresses the distribution of the predictors. With a Gaussian family and identity link the GLM is exactly OLS. With a log link, $\mu = \exp(\eta)$, predictions are always positive and $\exp(\beta_j)$ is a multiplicative effect. With a logit link, $\log\frac{p}{1-p} = \eta$, probabilities stay in (0, 1) and $\exp(\beta_j)$ is an odds ratio.

### 6.3 Generalized additive models

$$g\big(\mathbb{E}[Y\mid X]\big) = \beta_0 + s_1(X_1) + \dots + s_p(X_p)$$

Each $s_j(x)=\sum_k \beta_{jk}B_k(x)$ is a penalised B-spline (P-spline; Eilers & Marx, 1996). Coefficients minimise *deviance* $+ \sum_j \lambda_j\,\beta_j^\top S_j\beta_j$, where $S_j$ penalises second differences (roughness). The smoothing parameter $\lambda$ trades bias (large λ → straight line) against variance (small λ → wiggly curve); the effective degrees of freedom (EDoF) summarise the resulting complexity. The model is **additive**: interactions are present only if specified, e.g. by a tensor-product smooth $te(X_1, X_2)$.

### 6.4 XGBoost and SHAP

XGBoost fits an additive ensemble of regression trees by gradient boosting with regularisation (Chen & Guestrin, 2016). SHAP decomposes each prediction as $\hat f(x) = \phi_0 + \sum_j \phi_j(x)$, where $\phi_j$ is the Shapley value of feature $j$ — its average marginal contribution over all feature orderings — computed exactly for trees by TreeSHAP (Lundberg et al., 2020). SHAP values explain the **model's** output; they are not causal effects.

## 7. Experimental setup

| Experiment | Models | Library | Notebook |
|---|---|---|---|
| 1 | OLS: T only; multivariable; + T² | statsmodels 0.15 | 02 |
| 2 | GLM: Gaussian/identity, Gaussian/log, Gamma/log, Gamma/log + T²; logistic vs linear-probability demo | statsmodels | 02 |
| 3 | GAM: s(T) demos; Gaussian and Gamma(log) GAMs; linear-T ablation; te(T, trend) | pyGAM 0.12 | 03 |
| 4 | XGBoost + TreeSHAP | xgboost 3.4, shap 0.54 | 04 |
| — | Comparison, bootstrap | numpy, pandas | 05 |

GLM/OLS linear predictor: T + (T − Td) + solar + wind + trend + sin/cos(day-of-year) + day-of-week (factor) + lockdown.

GAM terms: s(T, 20 basis) + s(T − Td) + s(solar) + s(wind) + **l**(trend) + **cyclic** s(day-of-year) + f(day-of-week) + l(lockdown). Trend is linear because a spline cannot extrapolate a trend sensibly. One shared λ was chosen on validation from a 13-point grid (10⁻² to 10⁴) by a parsimony rule: the smoothest model within 2% of the minimum validation RMSE. Selected: λ = 10 (Gaussian, EDoF ≈ 52 on train + validation), λ = 3.16 (Gamma). The minimum-RMSE λ (0.32, EDoF ≈ 77) produced visibly over-fitted wiggles for minor terms.

XGBoost: learning rate 0.03, subsample 0.8, colsample 0.8, min child weight 5; depth chosen from {3, 4, 6} with early stopping on validation (150 rounds patience). Selected depth 3, 681 trees. Seed 42 throughout.

## 8. Results

### 8.1 The temperature response is a threshold, not a U

* Correlation of supply with mean temperature: r = 0.68.
* After removing year-to-year growth, the binned response is flat (0.77–0.82 of the annual mean) from 13 °C to about 22 °C, then rises to 1.27 at 33 °C (`plots/eda_05_normalised_energy_vs_temperature.png`).
* A quadratic fitted to the normalised data has its vertex at 17.2 °C, with only 5.8% of days below it — a parabola would imply a heating up-turn the binned data do not show.
* Within winter (Dec–Feb), warmer days have *higher* normalised supply (r = +0.38), the opposite of a heating signal.
* In the raw scatter the LOWESS curve even bends down at the hottest temperatures; this is a confounding artefact (many of the hottest days fall in earlier, lower-demand years) and disappears once growth is controlled.

**Conclusion:** West Bengal (daily-mean temperatures 13.7–33.6 °C) has a cooling load and essentially no heating load. The relevant non-linearity is a threshold near 22 °C.

### 8.2 Experiment 1 — OLS

* Simple OLS on training data: energy = 39.2 + 3.66·T, R² = 0.57. It over-predicts the cold regime and under-predicts the hot regime (`plots/ols_simple_fit.png`).
* Multivariable OLS: R² (train) = 0.73. Diagnostics (`plots/ols_residual_diagnostics.png`): curved residual-vs-fitted LOWESS; heavy lower tail (outages); Breusch–Pagan p ≈ 10⁻²⁵ (heteroscedasticity); Durbin–Watson 0.34, lag-1 autocorrelation 0.83. HAC standard errors for weather, trend and seasonal terms are 2–3× the iid ones, and the humidity, solar and wind terms lose conventional significance (HAC p ≈ 0.08–0.12).
* Residuals plotted against temperature show the missing curvature directly (`plots/ols_residual_vs_temperature.png`).
* Adding T² raised training R² to 0.77 (T² HAC p ≈ 3 × 10⁻¹⁶) — non-linearity can be captured parametrically.
* **Sensitivity of the temperature slope to controls** (HAC, training): T only 3.66 MU/°C; + trend 3.77; + seasonality 3.50; + calendar 3.57; full model 3.11. The ≈ 20% range shows the coefficient is conditional on the specification — a predictive association, not a causal constant.

### 8.3 Experiment 2 — GLMs

* **Gaussian/identity GLM = OLS**: coefficient and prediction differences of exactly 0 to machine precision.
* **Gamma defensibility.** Target strictly positive (min 51.5 MU); skewness only 0.73. The residual spread grows with the mean, with a log–log slope of residual SD on fitted mean of **0.51** (`plots/glm_mean_variance_check.png`): between Gaussian (0) and Gamma (1). Gamma/log is therefore defensible but not exact, so it was compared with Gaussian/log to isolate the family effect.
* **Gamma/log coefficients** (multiplicative): +2.47% per °C, +2.60% per year of trend, −3.86% on Sundays vs Mondays, −24% during lockdown (`outputs/tables/gamma_glm_coefficients.csv`).
* **Link experiment** (`plots/glm_link_function_comparison.png`). For a typical April weekday, the predicted increase from 20 °C to 30 °C is 31.1 MU at both the 2014 and 2022 trend levels under the identity link, but 30.3 → 37.2 MU (Gamma/log) and 34.5 → 43.4 MU (Gaussian/log) under the log link: the log link gives a convex temperature response whose MU impact grows with the level of demand.
* **Logit demo** (`plots/glm_logit_link_demo.png`). For an illustrative binary event — supply > 1.10 × the preceding 365-day mean (event rate 35% train, 36% test) — the linear probability model produced 111 negative "probabilities" on the 585 test days; the logistic GLM produced none. Both have test AUC 0.986 (same ranking, one predictor), but the Brier score is 0.098 (clipped LPM) vs 0.052 (logit). The odds ratio is 2.59 per °C.

GLM performance:

| Model | Val MAE | Val R² | Test MAE | Test RMSE | Test R² | Test bias |
|---|---|---|---|---|---|---|
| OLS (temperature only) | 21.16 | 0.16 | 34.03 | 39.82 | −0.27 | +33.8 |
| OLS (linear) = Gaussian GLM (identity) | 12.47 | 0.71 | 17.82 | 22.61 | 0.59 | +12.2 |
| OLS (quadratic temp) | 11.58 | 0.76 | 16.01 | 19.83 | 0.69 | +11.9 |
| Gaussian GLM (log) | 10.75 | 0.78 | 15.44 | 18.84 | 0.72 | +10.3 |
| Gamma GLM (log) | 11.41 | 0.76 | 16.80 | 20.78 | 0.65 | +12.4 |
| Gamma GLM (log, quadratic temp) | 10.53 | 0.80 | 14.81 | 18.00 | 0.74 | +11.9 |

The **link** matters more than the **family**. Gamma deviance residuals no longer fan out with the level (`plots/gamma_glm_residual_diagnostics.png`), but curvature and autocorrelation (lag-1 0.83) remain.

### 8.4 Experiment 3 — GAMs

* **Temperature-only spline** (`plots/gam_linear_vs_spline_temperature.png`): the spline learns the flat-then-steep shape without it being specified; no cold-end up-turn.
* **Smoothing parameter** (`plots/gam_smoothing_parameter_effect.png`): λ = 10⁷ gives a straight line (EDoF 2.0); λ = 10⁻³ gives EDoF 29.7 and wiggles at the sparse edges.
* **Effect of calendar controls on s(T)** (`plots/gam_temperature_smooth_with_without_controls.png`): adding trend, cyclic day-of-year, day-of-week and lockdown *steepens* the warm branch and removes a spurious hot-end dip; the total effect across the temperature range grows from 56 to 73 MU. The shape survives both specifications. Temperature and day-of-year are correlated, so the split of credit between them is not unique (concurvity).
* **Main GAM partial effects** (`plots/gam_partial_effects.png`, `plots/gam_temperature_smooth_final.png`): the temperature smooth has slope ≈ 0.6 MU/°C over 16–22 °C and ≈ 7.0 MU/°C over 26–32 °C. Humidity, solar and wind effects are a few MU and non-monotonic, with wide bands where data are sparse. Sundays are ≈ 6 MU below the weekly average; the lockdown ≈ 27 MU lower. Confidence bands assume independent errors and are therefore too narrow.

| Model | Val MAE | Val R² | Test MAE | Test RMSE | Test R² | Test bias |
|---|---|---|---|---|---|---|
| Gaussian GAM (linear temp) — ablation | 11.03 | 0.78 | 16.42 | 21.36 | 0.64 | +12.4 |
| Gaussian GAM | 10.24 | 0.81 | 15.88 | 20.95 | 0.65 | +13.5 |
| Gamma GAM (log) | **8.85** | **0.85** | 15.25 | 19.53 | 0.69 | +13.9 |
| te(T, trend) GAM — exploratory | 7.58 | 0.88 | 15.72 | 17.85 | 0.74 | +15.1 |

Replacing the linear temperature term with a spline improves both periods with everything else unchanged. The exploratory tensor-product GAM shows the warm branch roughly doubling in steepness between 2014 and 2020 while the cool branch is unchanged (`plots/gam_tensor_temperature_trend.png`), and is the best model on validation — direct evidence that the additive structure is a simplification. Residuals of the Gaussian GAM: curvature removed, lag-1 autocorrelation 0.76 (`plots/gam_residual_diagnostics.png`).

### 8.5 Experiment 4 — XGBoost and SHAP

* Depth 3 / 681 trees selected (validation MAE 10.17 vs 12.86 and 14.13 for depths 4 and 6).
* Validation MAE 10.17, R² 0.79; **test MAE 13.91, RMSE 17.52, R² 0.75, bias +10.4**.
* **Trend extrapolation** (`plots/xgb_trend_extrapolation.png`): partial dependence on trend is flat beyond the end of the training data; XGBoost predicts the test period at the 2022 level.
* **SHAP importance** (mean |SHAP|, MU): temperature 16.2, trend 9.1, day-of-year 2.9, day-of-week 2.0, dew-point depression 1.2, lockdown 1.0, solar 0.7, wind 0.5 (`plots/xgb_shap_summary.png`).
* **SHAP vs GAM** (`plots/xgb_shap_temperature_vs_gam.png`): per-day SHAP temperature values correlate with the centred GAM smooth at **r = 0.986** (RMS difference 6.3 MU). Both learn the same threshold shape; the GAM's warm branch rises further, and SHAP values scatter vertically because XGBoost's temperature contribution varies with other features. Colouring by year shows larger hot-day contributions in later years, matching the tensor-product GAM.

## 9. Comparative analysis

Full table: `outputs/tables/model_comparison.csv`; figure: `plots/comparison_metrics_bars.png`.

| Model | Val MAE | Test MAE | Test RMSE | Test R² | Test bias | Test error SD |
|---|---|---|---|---|---|---|
| OLS (linear) | 12.47 | 17.82 | 22.61 | 0.59 | +12.2 | 19.0 |
| OLS (quadratic temp) | 11.58 | 16.01 | 19.83 | 0.69 | +11.9 | 15.8 |
| Gaussian GLM (log) | 10.75 | 15.44 | 18.84 | 0.72 | +10.3 | 15.8 |
| Gamma GLM (log) | 11.41 | 16.80 | 20.78 | 0.65 | +12.4 | 16.7 |
| Gamma GLM (log, quadratic temp) | 10.53 | 14.81 | 18.00 | 0.74 | +11.9 | 13.5 |
| Gaussian GAM | 10.24 | 15.88 | 20.95 | 0.65 | +13.5 | 16.0 |
| Gamma GAM (log) | **8.85** | 15.25 | 19.53 | 0.69 | +13.9 | 13.8 |
| XGBoost | 10.16 | **13.91** | **17.52** | **0.75** | +10.4 | 14.1 |

Block-bootstrap 95% intervals for test-MAE differences (negative = first model better):

| Comparison | Difference (MU) | 95% CI | Distinguishable? |
|---|---|---|---|
| Gaussian GAM − OLS (linear) | −1.94 | [−3.81, −0.20] | Yes |
| Gaussian GLM (log) − OLS (linear) | −2.38 | [−3.85, −0.51] | Yes |
| Gamma GLM (log, T²) − Gaussian GAM | −1.07 | [−3.45, 1.62] | No |
| XGBoost − Gaussian GAM | −1.97 | [−3.79, 0.10] | No |
| XGBoost − Gamma GLM (log, T²) | −0.90 | [−3.35, 1.02] | No |

**Which model performs best?** On validation, the Gamma GAM (log). On test, XGBoost has the lowest point estimates, but its advantage over the best GLM and the GAM is within block-bootstrap uncertainty. Every model under-predicts the test period by 10–14 MU on average, and the error is seasonal: the 2023 pre-monsoon and monsoon are under-predicted most and winter 2022 is slightly over-predicted (`plots/comparison_test_timeseries.png`; `outputs/tables/comparison_mae_by_season.csv`). XGBoost's smaller bias arises because it holds the 2022 level rather than extrapolating a fitted trend, not from better knowledge of growth.

**Does GAM improve on a linear model?** Yes, on both periods, with a statistically distinguishable test improvement, and it removes the residual curvature. Part of the gain is available parametrically (log link, T²); the GAM's distinctive contribution is that it revealed the threshold shape without it being specified.

**Did GLMs help?** The log link gave the largest single parametric gain (test MAE 17.8 → 15.4). The Gamma family stabilised residual spread but did not improve point accuracy, consistent with a variance–mean slope of ≈ 0.5.

**Most interpretable:** GLMs (one coefficient per effect, % effects under the log link) and GAMs (one curve per effect). XGBoost needs SHAP, which approximates a non-additive model.

**Most restrictive assumptions:** OLS (linear mean, constant variance, independence). No model here addresses residual autocorrelation.

**Is XGBoost worth the complexity?** Not clearly, for this purpose: its test advantage is not distinguishable, it is worse than the Gamma GAM on validation, it cannot extrapolate growth by construction, and the relationship it learns for temperature closely matches the GAM smooth.

## 10. Limitations

* **Daily, not hourly data.** Daily totals average away the evening peak and the timing of cooling loads; time-of-day effects cannot be modelled.
* **Energy met ≠ demand.** Outages (cyclones), load-shedding and supply constraints reduce the target independently of demand. The models describe supply.
* **Temporal autocorrelation.** Lag-1 residual autocorrelation is 0.76–0.83 in every model. Coefficient uncertainty was handled with HAC standard errors and test uncertainty with a block bootstrap, but GAM confidence bands are too narrow and no model exploits persistence (lagged terms or ARMA errors would).
* **Growth and its extrapolation.** A single linear (or log-linear) trend cannot capture the accelerating 2023–24 growth or the growing temperature sensitivity; this dominates test error. Population and GDP adjustment (as in Hunt & Bloomfield, 2025) or a time-varying trend would address it.
* **Confounding.** Temperature is entangled with season, humidity, agricultural and festival calendars, and economic growth. Estimated temperature effects changed by ≈ 20% across specifications. All findings are **predictive associations**; none is causal, and SHAP does not change this.
* **Multicollinearity / concurvity.** Reduced by feature selection (VIFs < 10), but the split of credit between temperature and day-of-year smooths is not unique.
* **Missing covariates.** No public-holiday calendar, prices, or population/economic indicators were used.
* **Extrapolation in temperature.** Few days exceed 32 °C or fall below 15 °C; smooth estimates there are uncertain, and no model should be used outside 13.7–33.6 °C.
* **Unit assumptions.** Solar radiation units were inferred from magnitudes.
* **Generalisation.** West Bengal has a warm climate with no heating load; states with cold winters (e.g. in northern India) may show a genuine U-shape. The models should not be transferred without refitting.
* **Single split.** One train/validation/test split was used; rolling-origin evaluation would give a fuller picture.

## 11. Conclusion

For West Bengal's daily electricity supply, the textbook assumptions of linear regression fail in three ways: the temperature effect is non-linear, variance grows with the level, and errors are strongly autocorrelated. GLMs addressed the second issue and — through the log link — part of the first; the link mattered more than the distribution family. A GAM addressed the non-linearity directly and showed that the relationship is a threshold near 22 °C, not the U-shape often assumed for demand. An unconstrained XGBoost model learned essentially the same temperature relationship (SHAP r = 0.99 with the GAM smooth) and reached similar accuracy, so in this application the interpretable additive model gives up little. The largest remaining errors come from growth that accelerated beyond the training period and from a temperature sensitivity that is itself increasing over time — problems of non-stationarity rather than of functional form.

## 12. References

1. Hunt, K. M. R., & Bloomfield, H. C. (2025). *Daily electricity demand data for Indian states (2014–2024)* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14983362 (CC BY 4.0).
2. Hunt, K. M. R., & Bloomfield, H. C. (2025). Building and explaining data-driven energy demand models for Indian states. *Environmental Research: Energy*, 2(2), 025003. https://doi.org/10.1088/2753-3751/adc7bc
3. Nelder, J. A., & Wedderburn, R. W. M. (1972). Generalized linear models. *Journal of the Royal Statistical Society, Series A*, 135(3), 370–384.
4. McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models* (2nd ed.). Chapman & Hall.
5. Hastie, T., & Tibshirani, R. (1986). Generalized additive models. *Statistical Science*, 1(3), 297–318.
6. Wood, S. N. (2017). *Generalized Additive Models: An Introduction with R* (2nd ed.). CRC Press.
7. Eilers, P. H. C., & Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2), 89–121.
8. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
9. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
10. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
11. Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
12. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
13. Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049.

**Software.** Python 3; pandas; NumPy; statsmodels (Seabold & Perktold, 2010, *Proc. 9th Python in Science Conf.*); scikit-learn (Pedregosa et al., 2011, *JMLR* 12, 2825–2830); pyGAM (Servén & Brummitt, 2018, https://github.com/dswah/pyGAM); XGBoost; SHAP; Matplotlib (Hunter, 2007, *Computing in Science & Engineering* 9(3), 90–95); seaborn (Waskom, 2021, *JOSS* 6(60), 3021); python-pptx. Exact versions in `requirements.txt`.
