import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from preprocess import get_preprocessor
from sklearn.pipeline import Pipeline

# Load data
df = pd.read_csv("data/iris.csv")

X = df.drop(["Id", "Species"], axis=1)
y = df["Species"]

numeric_features = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "RandomForest": RandomForestClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=200),
    "KNN": KNeighborsClassifier()
}

best_model = None
best_score = 0

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", get_preprocessor(numeric_features)),
        ("model", model)
    ])

    scores = cross_val_score(pipeline, X_train, y_train, cv=5)
    avg_score = scores.mean()

    print(name, avg_score)

    if avg_score > best_score:
        best_score = avg_score
        best_model = pipeline

# Train best model
best_model.fit(X_train, y_train)

# Save model
joblib.dump(best_model, "models/model.pkl")

print("Best model saved with score:", best_score)