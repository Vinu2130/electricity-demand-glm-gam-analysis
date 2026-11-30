| comparison                                       |   MAE_difference |   CI_low |   CI_high | CI_excludes_0   |
|:-------------------------------------------------|-----------------:|---------:|----------:|:----------------|
| Gaussian GAM  −  OLS (linear)                    |           -1.937 |   -3.812 |    -0.199 | True            |
| Gaussian GLM (log)  −  OLS (linear)              |           -2.375 |   -3.849 |    -0.512 | True            |
| Gamma GLM (log, quadratic temp)  −  Gaussian GAM |           -1.072 |   -3.446 |     1.615 | False           |
| XGBoost  −  Gaussian GAM                         |           -1.973 |   -3.789 |     0.096 | False           |
| XGBoost  −  Gamma GLM (log, quadratic temp)      |           -0.901 |   -3.348 |     1.019 | False           |
