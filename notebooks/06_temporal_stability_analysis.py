import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

# Load saved predictions
# Replace this path with the actual prediction file.
df = pd.read_csv("outputs/predictions/model_predictions.csv")

# Expected columns:
# date, actual, OLS, GAM, XGBoost

df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year

models = ["OLS", "GAM", "XGBoost"]

# Calculate MAE separately for each year
yearly_results = []

for year, group in df.groupby("year"):
    for model in models:
        mae = mean_absolute_error(
            group["actual"],
            group[model]
        )

        yearly_results.append({
            "Year": year,
            "Model": model,
            "MAE": mae
        })

results = pd.DataFrame(yearly_results)

print(results)

# Compare models across years
comparison = results.pivot(
    index="Year",
    columns="Model",
    values="MAE"
)

print(comparison)

comparison.plot(
    marker="o",
    figsize=(10, 5)
)

plt.title("Year-wise Model Prediction Error")
plt.xlabel("Year")
plt.ylabel("MAE (MU/day)")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "outputs/plots/yearwise_model_stability.png"
)
plt.show()

results.to_csv(
    "outputs/tables/yearwise_model_stability.csv",
    index=False
)

