
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error

# Existing prediction folder
folder = Path("outputs/metrics/predictions")

files = [
    "gam_test.csv",
    "linear_glm_test.csv",
    "xgb_test.csv"
]

all_results = []

for filename in files:

    df = pd.read_csv(folder / filename)

    # Convert date and actual values
    df["date"] = pd.to_datetime(df["date"])
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    df["year"] = df["date"].dt.year

    # Every column other than date, actual and year is a prediction
    model_columns = [
        col for col in df.columns
        if col not in ["date", "actual", "year"]
    ]

    for year, group in df.groupby("year"):

        for model in model_columns:

            predicted = pd.to_numeric(
                group[model], errors="coerce"
            )

            valid = group["actual"].notna() & predicted.notna()

            if valid.sum() == 0:
                continue

            mae = mean_absolute_error(
                group.loc[valid, "actual"],
                predicted.loc[valid]
            )

            all_results.append({
                "Year": year,
                "Model": model,
                "MAE": mae
            })

# Create results table
results = pd.DataFrame(all_results)

print("\nYEAR-WISE MODEL PERFORMANCE")
print(results.to_string(index=False))

# Save results inside the existing prediction folder
results.to_csv(
    folder / "yearwise_model_stability.csv",
    index=False
)

# Plot model performance
comparison = results.pivot(
    index="Year",
    columns="Model",
    values="MAE"
)

comparison.plot(marker="o", figsize=(12, 6))

plt.title("Year-wise Model Prediction Error")
plt.xlabel("Year")
plt.ylabel("MAE (MU/day)")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    folder / "yearwise_model_stability.png",
    dpi=300
)

plt.show()
