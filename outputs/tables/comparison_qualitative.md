| model                | interpretability                                  | key assumptions                                              | complexity                         |
|:---------------------|:--------------------------------------------------|:-------------------------------------------------------------|:-----------------------------------|
| OLS (linear)         | Coefficients in MU per unit                       | Linear, additive mean; constant variance; independent errors | 15 parameters                      |
| OLS (quadratic temp) | Coefficients; curve is a parabola by construction | Parabolic temperature effect; constant variance              | 16 parameters                      |
| Gaussian GLM (log)   | exp(β): % change per unit                         | Log-linear mean; constant variance                           | 15 parameters                      |
| Gamma GLM (log)      | exp(β): % change per unit                         | Log-linear mean; Var ∝ μ²; positive response                 | 15 parameters + dispersion         |
| Gaussian GAM         | One plotted curve per feature                     | Additive smooth effects; constant variance                   | ≈ 52 effective d.f.                |
| Gamma GAM (log)      | One curve per feature, in % of the mean           | Additive on log scale; Var ∝ μ²                              | ≈ 59 effective d.f. (training fit) |
| XGBoost              | Post-hoc only (SHAP)                              | Few assumptions; cannot extrapolate beyond training range    | 681 trees, depth 3                 |
