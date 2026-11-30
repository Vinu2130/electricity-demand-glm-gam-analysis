| model                           | split      |    MAE |   RMSE |     R2 |   MAPE_% |   Bias |
|:--------------------------------|:-----------|-------:|-------:|-------:|---------:|-------:|
| OLS (temperature only)          | validation | 21.158 | 25.477 |  0.162 |   12.697 | 19.546 |
| OLS (temperature only)          | test       | 34.026 | 39.819 | -0.269 |   18.834 | 33.765 |
| OLS (linear)                    | validation | 12.470 | 14.913 |  0.713 |    8.252 |  1.298 |
| OLS (linear)                    | test       | 17.817 | 22.606 |  0.591 |    9.816 | 12.212 |
| OLS (quadratic temp)            | validation | 11.578 | 13.706 |  0.758 |    7.662 |  1.667 |
| OLS (quadratic temp)            | test       | 16.006 | 19.832 |  0.685 |    8.792 | 11.928 |
| Gaussian GLM (identity)         | validation | 12.470 | 14.913 |  0.713 |    8.252 |  1.298 |
| Gaussian GLM (identity)         | test       | 17.817 | 22.606 |  0.591 |    9.816 | 12.212 |
| Gaussian GLM (log)              | validation | 10.755 | 13.148 |  0.777 |    7.308 | -1.355 |
| Gaussian GLM (log)              | test       | 15.442 | 18.840 |  0.716 |    8.783 | 10.270 |
| Gamma GLM (log)                 | validation | 11.410 | 13.753 |  0.756 |    7.564 |  0.888 |
| Gamma GLM (log)                 | test       | 16.803 | 20.778 |  0.655 |    9.341 | 12.398 |
| Gamma GLM (log, quadratic temp) | validation | 10.529 | 12.590 |  0.795 |    6.958 |  1.345 |
| Gamma GLM (log, quadratic temp) | test       | 14.809 | 17.997 |  0.741 |    8.290 | 11.884 |
