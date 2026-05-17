import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

FEATURE_COLS = [
    "momentum_20",
    "volatility_20",
    "ma_ratio_20",
    "reversal_5",
]

TARGET_COL = "future_return_5"


def load_features(feature_path="features.csv"):
    df = pd.read_csv(feature_path, parse_dates=["date"])

    print("Features head:")
    print(df.head())

    print("\nFeatures shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    return df

def prepare_xy(df):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    print("\nX head:")
    print(X.head())

    print("\ny head:")
    print(y.head())

    print("\nX shape:")
    print(X.shape)

    print("\ny shape:")
    print(y.shape)

    return X, y

def time_train_test_split(df, train_ratio=0.8):
    """
    Split the dataset by date.
    The first 80% of dates are used for training,
    and the remaining 20% are used for testing.
    """

    unique_dates = sorted(df["date"].unique())
    split_idx = int(len(unique_dates) * train_ratio)
    split_date = unique_dates[split_idx]

    train_df = df[df["date"] < split_date].copy()
    test_df = df[df["date"] >= split_date].copy()

    print("\nSplit date:")
    print(split_date)

    print("\nTrain date range:")
    print(train_df["date"].min(), "to", train_df["date"].max())

    print("\nTest date range:")
    print(test_df["date"].min(), "to", test_df["date"].max())

    print("\nTrain shape:")
    print(train_df.shape)

    print("\nTest shape:")
    print(test_df.shape)

    return train_df, test_df

def train_model(train_df, test_df):
    """
    Train a Ridge Regression model to predict 5-day forward returns.
    """

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]

    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]

    # Standardize features using only training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    test_df = test_df.copy()
    test_df["predicted_return_5"] = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, test_df["predicted_return_5"])
    r2 = r2_score(y_test, test_df["predicted_return_5"])

    print("\nModel performance:")
    print("MSE:", mse)
    print("R2:", r2)

    print("\nModel coefficients:")
    for feature, coef in zip(FEATURE_COLS, model.coef_):
        print(f"{feature}: {coef:.6f}")

    print("\nPredictions head:")
    print(test_df[["date", "ticker", TARGET_COL, "predicted_return_5"]].head())

    predictions = test_df[
        [
            "date",
            "ticker",
            TARGET_COL,
            "predicted_return_5",
        ]
    ].copy()

    predictions.to_csv("predictions.csv", index=False)

    print("\nSaved predictions to predictions.csv")
    print(predictions.head())
    return test_df, model, scaler


if __name__ == "__main__":
    df = load_features()
    X, y = prepare_xy(df)
    train_df, test_df = time_train_test_split(df)
    predictions_df, model, scaler = train_model(train_df, test_df)