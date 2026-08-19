from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Configuration

BASE = Path(__file__).resolve().parents[1]

DATA_FILE = BASE / "data" / "Current Measurement Comparison - CT (6).csv"

FIG_DIR = BASE / "output" / "figures"
REP_DIR = BASE / "output" / "reports"

FIG_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

# Read CSV
 
df = pd.read_csv(DATA_FILE)

# First column = Reference (Clamp Meter)
reference = df.columns[0]

# Remaining columns = CT Sensors
sensors = list(df.columns[1:])

print("Reference :", reference)
print("Sensors :", sensors)

# Create Summary
 
summary = []

###########################################################
# Graph 1
###########################################################

plt.figure(figsize=(9,6))

plt.plot(
    df[reference],
    df[reference],
    color="black",
    linewidth=2,
    label="Ideal"
)

for sensor in sensors:

    plt.plot(
        df[reference],
        df[sensor],
        marker="o",
        linewidth=2,
        label=sensor
    )

plt.grid(True)

plt.xlabel("Clamp Meter (A)")
plt.ylabel("Measured Current (A)")
plt.title("Current Measurement Comparison")

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR / "01_Current_Comparison.png",
    dpi=300
)

plt.close()

###########################################################
# Graph 2 Error
###########################################################

plt.figure(figsize=(9,6))

for sensor in sensors:

    error = (
        (df[sensor] - df[reference])
        / df[reference]
    ) * 100

    plt.plot(
        df[reference],
        error,
        marker="o",
        linewidth=2,
        label=sensor
    )

plt.axhline(0,color="black",linestyle="--")

plt.grid(True)

plt.xlabel("Clamp Meter (A)")
plt.ylabel("Error (%)")

plt.title("Measurement Error")

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR / "02_Error.png",
    dpi=300
)

plt.close()

###########################################################
# Graph 3 Accuracy
###########################################################

plt.figure(figsize=(9,6))

for sensor in sensors:

    error = (
        (df[sensor]-df[reference])
        / df[reference]
    )*100

    accuracy = 100 - np.abs(error)

    plt.plot(
        df[reference],
        accuracy,
        marker="o",
        linewidth=2,
        label=sensor
    )

plt.grid(True)

plt.xlabel("Clamp Meter (A)")
plt.ylabel("Accuracy (%)")

plt.title("Measurement Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR / "03_Accuracy.png",
    dpi=300
)

plt.close()

###########################################################
# Statistics
###########################################################

for sensor in sensors:

    measured = df[sensor]

    reference_current = df[reference]

    error = (
        measured-reference_current
    )/reference_current*100

    summary.append({

        "Sensor":sensor,

        "Mean Error (%)":
            error.mean(),

        "Std Dev (%)":
            error.std(),

        "Maximum Error (%)":
            np.abs(error).max(),

        "Accuracy (%)":
            (100-np.abs(error)).mean(),

        "MAE":
            mean_absolute_error(
                reference_current,
                measured
            ),

        "RMSE":
            np.sqrt(
                mean_squared_error(
                    reference_current,
                    measured
                )
            ),

        "R²":
            r2_score(
                reference_current,
                measured
            )

    })

# Save Summary

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REP_DIR / "Summary.csv",
    index=False
)

print(summary_df)

print("\nAnalysis Complete.")