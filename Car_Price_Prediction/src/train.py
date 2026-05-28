import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/car data.csv")

# ---------------- CLEAN COLUMN NAMES ----------------
df.columns = df.columns.str.strip()

# ---------------- UNIFY COLUMN NAMES (IMPORTANT FIX) ----------------
df.rename(columns={
    "Driven_kms": "Kms_Driven",
    "Selling_type": "Seller_Type"
}, inplace=True)

# ---------------- FEATURE ENGINEERING ----------------
df["Car_Age"] = 2026 - df["Car_Age"] if "Car_Age" in df.columns else 2026 - df["Year"]

df.drop(["Car_Name", "Year"], axis=1, errors="ignore", inplace=True)

# ---------------- SPLIT ----------------
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

print("FINAL FEATURES:", X.columns.tolist())

# ---------------- COLUMNS ----------------
cat_features = ["Fuel_Type", "Seller_Type", "Transmission"]
num_features = ["Present_Price", "Kms_Driven", "Owner", "Car_Age"]

# ---------------- PREPROCESSOR ----------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ],
    remainder="passthrough"
)

# ---------------- MODEL ----------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ))
])

# ---------------- TRAIN ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

# ---------------- SAVE ----------------
joblib.dump(model, "models/car_price_model.pkl")

print("✅ MODEL TRAINED SUCCESSFULLY (CLEAN VERSION)")