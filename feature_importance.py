
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained Random Forest model
model = joblib.load("best_house_price_model.pkl")

# Feature names
features = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

# Get feature importance
importance = model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

# Plot graph
plt.figure(figsize=(9, 6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance_df
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig("dataset/feature_importance.png")
plt.show()

print("\nFeature importance graph saved!")
