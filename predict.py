import joblib
import pandas as pd

model = joblib.load("best_house_price_model.pkl")

print("=" * 50)
print("   RANDOM FOREST HOUSE PRICE PREDICTION")
print("=" * 50)

features = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

values = []

for feature in features:
    value = float(input(f"Enter {feature}: "))
    values.append(value)

input_data = pd.DataFrame([values], columns=features)

prediction = model.predict(input_data)[0]

print("\n" + "=" * 50)
print("PREDICTION RESULT")
print("=" * 50)

print(f"Predicted House Value: ${prediction * 100000:,.2f}")

print("\nModel: Random Forest Regressor")
print("Prediction completed successfully!")