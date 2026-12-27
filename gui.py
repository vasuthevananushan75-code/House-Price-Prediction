
import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib
import os
import sys

# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

BG = "#101827"
PANEL = "#1C293D"
BLUE = "#3478F6"
GREEN = "#25C58B"
WHITE = "#F1F5F9"
MUTED = "#9AAAC0"

# ==========================================
# FIND MODEL FILE
# ==========================================

if getattr(sys, "frozen", False):
    application_path = sys._MEIPASS
else:
    application_path = os.path.dirname(
        os.path.abspath(__file__)
    )

model_path = os.path.join(
    application_path,
    "best_house_price_model.pkl"
)

# Load trained Random Forest model
try:
    model = joblib.load(model_path)
except Exception as error:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Model Loading Error",
        f"Unable to load trained model:\n{error}"
    )
    root.destroy()
    raise SystemExit(1)

# ==========================================
# INPUT FEATURES
# ==========================================

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

LABELS = {
    "MedInc": "Median Income",
    "HouseAge": "House Age",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude"
}

entries = {}

# ==========================================
# MAIN WINDOW
# ==========================================

root = tk.Tk()

root.title("AI House Price Predictor")
root.geometry("950x850")
root.configure(bg=BG)
root.resizable(False, False)

# ==========================================
# HEADER
# ==========================================

header = tk.Frame(
    root,
    bg=PANEL,
    height=105
)

header.pack(fill="x")
header.pack_propagate(False)

tk.Label(
    header,
    text="AI HOUSE PRICE PREDICTOR",
    font=("Arial", 25, "bold"),
    bg=PANEL,
    fg=WHITE
).pack(pady=(18, 5))

tk.Label(
    header,
    text="POWERED BY RANDOM FOREST MACHINE LEARNING",
    font=("Arial", 11),
    bg=PANEL,
    fg=MUTED
).pack()

# ==========================================
# MAIN CONTENT
# ==========================================

main = tk.Frame(
    root,
    bg=BG
)

main.pack(
    fill="both",
    expand=True,
    padx=45,
    pady=15
)

tk.Label(
    main,
    text="Enter Property Details",
    font=("Arial", 21, "bold"),
    bg=BG,
    fg=WHITE
).pack(pady=10)

# ==========================================
# INPUT FORM
# ==========================================

form = tk.Frame(
    main,
    bg=BG
)

form.pack(pady=5)

for index, feature in enumerate(FEATURES):

    row = index // 2
    col = index % 2

    field = tk.Frame(
        form,
        bg=PANEL,
        padx=12,
        pady=8
    )

    field.grid(
        row=row,
        column=col,
        padx=12,
        pady=7
    )

    tk.Label(
        field,
        text=LABELS[feature],
        font=("Arial", 11, "bold"),
        bg=PANEL,
        fg=WHITE,
        width=22,
        anchor="w"
    ).pack()

    entry = tk.Entry(
        field,
        font=("Arial", 12),
        width=23,
        bg="#34445D",
        fg=WHITE,
        insertbackground=WHITE,
        relief="flat"
    )

    entry.pack(
        pady=6,
        ipady=5
    )

    entries[feature] = entry

# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_price():

    values = {}

    try:

        # Check empty fields
        for feature in FEATURES:

            text = entries[feature].get().strip()

            if not text:

                messagebox.showwarning(
                    "Missing Input",
                    f"Please enter {LABELS[feature]}."
                )

                entries[feature].focus_set()
                return

            values[feature] = float(text)

        # Validate inputs
        if values["MedInc"] <= 0:
            raise ValueError(
                "Median Income must be positive."
            )

        if not 1 <= values["HouseAge"] <= 52:
            raise ValueError(
                "House Age must be between 1 and 52."
            )

        if values["AveRooms"] <= 0:
            raise ValueError(
                "Average Rooms must be positive."
            )

        if values["AveBedrms"] <= 0:
            raise ValueError(
                "Average Bedrooms must be positive."
            )

        if values["Population"] <= 0:
            raise ValueError(
                "Population must be positive."
            )

        if values["AveOccup"] <= 0:
            raise ValueError(
                "Average Occupancy must be positive."
            )

        if not 32 <= values["Latitude"] <= 42:
            raise ValueError(
                "Latitude must be within California range."
            )

        if not -125 <= values["Longitude"] <= -114:
            raise ValueError(
                "Longitude must be within California range."
            )

        # Prepare prediction input
        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        # Predict house price
        prediction = model.predict(input_data)[0]

        price = prediction * 100000

        # Update GUI result
        result_label.config(
            text=f"${price:,.2f}",
            fg=GREEN
        )

        result_status.config(
            text="Prediction completed successfully!",
            fg=GREEN
        )

        # Display result popup
        messagebox.showinfo(
            "Prediction Result",
            f"Predicted House Value:\n\n${price:,.2f}"
        )

    except ValueError as error:

        messagebox.showerror(
            "Input Error",
            str(error)
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )

# ==========================================
# CLEAR FUNCTION
# ==========================================

def clear_fields():

    for entry in entries.values():
        entry.delete(0, tk.END)

    result_label.config(
        text="$0.00",
        fg=WHITE
    )

    result_status.config(
        text="Enter property details to predict.",
        fg=MUTED
    )

# ==========================================
# BUTTONS
# ==========================================

buttons = tk.Frame(
    main,
    bg=BG
)

buttons.pack(pady=12)

tk.Button(
    buttons,
    text="PREDICT HOUSE PRICE",
    command=predict_price,
    font=("Arial", 12, "bold"),
    bg=GREEN,
    fg=WHITE,
    relief="flat",
    padx=25,
    pady=12,
    cursor="hand2"
).pack(side="left", padx=10)

tk.Button(
    buttons,
    text="CLEAR",
    command=clear_fields,
    font=("Arial", 12, "bold"),
    bg=BLUE,
    fg=WHITE,
    relief="flat",
    padx=25,
    pady=12,
    cursor="hand2"
).pack(side="left", padx=10)

# ==========================================
# RESULT PANEL
# ==========================================

result_panel = tk.Frame(
    main,
    bg=PANEL,
    padx=20,
    pady=15
)

result_panel.pack(
    fill="x",
    pady=12
)

tk.Label(
    result_panel,
    text="PREDICTED HOUSE VALUE",
    font=("Arial", 12, "bold"),
    bg=PANEL,
    fg=MUTED
).pack()

result_label = tk.Label(
    result_panel,
    text="$0.00",
    font=("Arial", 29, "bold"),
    bg=PANEL,
    fg=WHITE
)

result_label.pack(pady=7)

result_status = tk.Label(
    result_panel,
    text="Enter property details to predict.",
    font=("Arial", 10),
    bg=PANEL,
    fg=MUTED
)

result_status.pack()

# ==========================================
# FOOTER
# ==========================================

tk.Label(
    main,
    text="AI House Price Prediction | Random Forest Regressor",
    font=("Arial", 9),
    bg=BG,
    fg=MUTED
).pack(pady=8)

# ==========================================
# RUN APPLICATION
# ==========================================

root.mainloop()
