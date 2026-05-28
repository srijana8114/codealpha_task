import pandas as pd

def preprocess(df):
    # Feature Engineering
    df["Car_Age"] = 2026 - df["Year"]

    # Drop useless column
    df.drop(["Car_Name", "Year"], axis=1, inplace=True)

    # One hot encoding
    df = pd.get_dummies(df, drop_first=True)

    return df