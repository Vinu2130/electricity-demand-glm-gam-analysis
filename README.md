# Electricity Demand Modelling using GLMs and GAMs

## Project Overview

This project investigates the relationship between weather conditions and electricity supplied in West Bengal using statistical and machine learning approaches.

The study compares Ordinary Least Squares (OLS), Generalized Linear Models (GLMs), Generalized Additive Models (GAMs), and XGBoost.

## Objectives

- Investigate nonlinear temperature–electricity relationships.
- Compare different statistical response distributions and link functions.
- Evaluate the effectiveness of spline-based GAMs.
- Compare interpretable statistical models with XGBoost.
- Examine model generalization on temporally held-out data.

## Dataset

Daily electricity supply and weather data for West Bengal covering 2013–2024.

## Methods

1. Exploratory Data Analysis
2. Ordinary Least Squares
3. Generalized Linear Models
4. Generalized Additive Models
5. XGBoost and SHAP
6. Comparative evaluation

## Repository Structure

- `notebooks/`: Experimental notebooks
- `src/`: Supporting Python scripts
- `data/`: Dataset files, subject to sharing permissions
- `outputs/`: Experimental results and figures
- `report/`: Project report

## Reproducibility

Install dependencies using:

```bash
pip install -r requirements.txt
```

Run the notebooks in numerical order.

## Team
Mantej Singh Sohi - Problem formulation, model selection

Shanmukh Villuri - experimental analysis and report preparation

Soumya Kanta Das - Data collection and implementation

P. Vasundhara Vinuthna - Research direction, comparative evaluation, interpretation of results, and final project integration.


## AI Usage

AI tools were used to assist with implementation and debugging. The project team independently identified the research problem, explored and selected suitable modelling approaches, evaluated experimental findings and interpreted the results. AI-generated suggestions and code were treated as implementation assistance and reviewed by the team.

## Future Scope

Further investigation can explore the temporal stability of nonlinear temperature effects, seasonal differences in model performance and the generalization of statistical and machine learning models across different time periods
