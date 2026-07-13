import numpy as np
import pandas as pd

np.random.seed(42)

n = 200
genders = np.random.choice(["Male", "Female"], size=n, p=[0.44, 0.56])
ages = np.random.randint(18, 70, size=n)

# Create income with a few natural clusters baked in
income_cluster = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.2, 0.2, 0.2, 0.2, 0.2])
income_base = {0: 25, 1: 40, 2: 60, 3: 80, 4: 100}
annual_income = np.array([income_base[c] + np.random.normal(0, 6) for c in income_cluster]).clip(15, 140)

# Spending score correlates inversely/variedly with income to create 5 distinct segments
spending_base = {0: 20, 1: 75, 2: 50, 3: 20, 4: 80}
spending_score = np.array([spending_base[c] + np.random.normal(0, 8) for c in income_cluster]).clip(1, 100)

df = pd.DataFrame({
    "CustomerID": range(1, n + 1),
    "Gender": genders,
    "Age": ages,
    "Annual_Income_k": annual_income.round(1),
    "Spending_Score": spending_score.round(0).astype(int)
})

df.to_csv("data/Mall_Customers.csv", index=False)
print(df.head())
print(f"\nSaved {len(df)} rows to data/Mall_Customers.csv")
