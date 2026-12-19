
import pandas as pd
import numpy as np
from pathlib import Path

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ----------------------------------
# 1. PROJECT PATHS
# ----------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

# ----------------------------------
# 2. LOAD DATASETS
# ----------------------------------

train = pd.read_csv(DATA / "train_test.csv")

validation = pd.read_csv(DATA / "validation.csv")

template = pd.read_csv(
    DATA / "validation_predictions_template.csv"
)

december = pd.read_csv(
    DATA / "december_chart_inputs.csv"
)

print("Training shape:", train.shape)
print("Validation shape:", validation.shape)

# ----------------------------------
# 3. FEATURE ENGINEERING
# ----------------------------------

def prepare_features(df):

    X = df[
        [
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "date"
        ]
    ].copy()

    # Convert date
    dates = pd.to_datetime(X.pop("date"))

    # Extract date features
    X["year"] = dates.dt.year
    X["month"] = dates.dt.month
    X["day"] = dates.dt.day
    X["dayofweek"] = dates.dt.dayofweek
    X["dayofyear"] = dates.dt.dayofyear

    # Categorical features
    categorical = [
        "pickup",
        "delivery",
        "equipment"
    ]

    for col in categorical:
        X[col] = (
            X[col]
            .fillna("Unknown")
            .astype(str)
        )

    # Numeric features
    numeric = [
        "distance",
        "weight",
        "year",
        "month",
        "day",
        "dayofweek",
        "dayofyear"
    ]

    for col in numeric:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    # Treat physically invalid negative weights as missing
    X.loc[X["weight"] < 0, "weight"] = np.nan

    return X


# Prepare training features
X = prepare_features(train)

y = pd.to_numeric(
    train["posted_rate"],
    errors="coerce"
)

if y.isna().any() or (y <= 0).any():
    raise ValueError("Invalid training target values")

# ----------------------------------
# 4. CHRONOLOGICAL DATA SPLIT
# ----------------------------------

dates = pd.to_datetime(train["date"])

train_mask = dates < "2025-09-01"

valid_mask = dates >= "2025-09-01"

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_valid = X.loc[valid_mask]
y_valid = y.loc[valid_mask]

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_valid))

# ----------------------------------
# 5. TRAIN CATBOOST MODEL
# ----------------------------------

cat_features = [
    "pickup",
    "delivery",
    "equipment"
]

model = CatBoostRegressor(
    iterations=1200,
    depth=8,
    learning_rate=0.04,
    loss_function="MAE",
    eval_metric="MAE",
    random_seed=42,
    verbose=200
)

model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_valid, y_valid),
    early_stopping_rounds=100
)

# ----------------------------------
# 6. MODEL EVALUATION
# ----------------------------------

valid_predictions = model.predict(X_valid)

mae = mean_absolute_error(
    y_valid,
    valid_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_valid,
        valid_predictions
    )
)

r2 = r2_score(
    y_valid,
    valid_predictions
)

print("\n----- VALIDATION RESULTS -----")

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))

# Save metrics
metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Value": [mae, rmse, r2]
})

metrics.to_csv(
    OUTPUTS / "validation_metrics.csv",
    index=False
)

# ----------------------------------
# 7. RETRAIN ON ALL TRAINING DATA
# ----------------------------------

best_iteration = model.best_iteration_

final_iterations = (
    best_iteration + 1
    if best_iteration is not None and best_iteration >= 0
    else 1200
)

final_model = CatBoostRegressor(
    iterations=final_iterations,
    depth=8,
    learning_rate=0.04,
    loss_function="MAE",
    random_seed=42,
    verbose=200
)

final_model.fit(
    X,
    y,
    cat_features=cat_features
)

# Save trained model
final_model.save_model(
    str(OUTPUTS / "freight_model.cbm")
)

# ----------------------------------
# 8. VALIDATION PREDICTIONS
# ----------------------------------

X_test = prepare_features(validation)

predictions = final_model.predict(X_test)

predictions = np.maximum(predictions, 0.01)

if len(predictions) != len(template):
    raise ValueError("Prediction count does not match template")

# Match predictions using load_id
prediction_map = dict(
    zip(validation["load_id"], predictions)
)

output = template.copy()

output["predicted_rate"] = (
    output["load_id"].map(prediction_map)
)

if output["predicted_rate"].isna().any():
    raise ValueError("Some validation IDs were not matched")

output.to_csv(
    ROOT / "validation_predictions.csv",
    index=False
)

# ----------------------------------
# 9. DECEMBER PREDICTIONS
# ----------------------------------

X_december = prepare_features(december)

december_predictions = final_model.predict(
    X_december
)

december["predicted_rate"] = np.maximum(
    december_predictions,
    0.01
)

# Save completed December predictions
december.to_csv(
    DATA / "december_chart_inputs.csv",
    index=False
)

december.to_csv(
    OUTPUTS / "december_predictions.csv",
    index=False
)

# ----------------------------------
# 10. FEATURE IMPORTANCE
# ----------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": final_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    OUTPUTS / "feature_importance.csv",
    index=False
)

print("\n----- COMPLETED -----")

print("Validation predictions:",
      len(output))

print("December predictions:",
      len(december))

print("Saved model:",
      OUTPUTS / "freight_model.cbm")

print("All output files created successfully.")
