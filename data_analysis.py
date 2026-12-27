
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("dataset/housing.csv")

os.makedirs("dataset", exist_ok=True)

# 1. House Price Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], bins=40, kde=True)
plt.title("House Price Distribution")
plt.xlabel("House Value ($100,000)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("dataset/price_distribution.png")
plt.show()
plt.close()

# 2. Income vs House Price
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x="MedInc",
    y="MedHouseVal",
    data=df,
    alpha=0.3
)
plt.title("Income vs House Price")
plt.xlabel("Median Income")
plt.ylabel("House Value ($100,000)")
plt.tight_layout()
plt.savefig("dataset/income_vs_price.png")
plt.show()
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("dataset/correlation_heatmap.png")
plt.show()
plt.close()

print("All visualizations created successfully!")
