import numpy as np
import pandas as pd
import cvxpy as cp

def load_predictions(prediction_path="predictions.csv"):
    predictions = pd.read_csv(prediction_path, parse_dates=["date"])

    print("Predictions head:")
    print(predictions.head())

    print("\nPredictions shape:")
    print(predictions.shape)

    print("\nDate range:")
    print(predictions["date"].min(), "to", predictions["date"].max())

    print("\nNumber of tickers:")
    print(predictions["ticker"].nunique())

    return predictions

def optimize_portfolio(mu, cov_matrix, risk_aversion=10.0, max_weight=0.3):
    """
    Solve a long-only mean-variance portfolio optimization problem.

    Objective:
        maximize mu^T w - risk_aversion * w^T Sigma w

    Constraints:
        sum(w) = 1
        0 <= w <= max_weight
    """

    n_assets = len(mu)

    w = cp.Variable(n_assets)

    expected_return = mu @ w
    risk = cp.quad_form(w, cov_matrix)

    objective = cp.Maximize(expected_return - risk_aversion * risk)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight,
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    return w.value

def optimize_one_day(predictions, date, risk_aversion=10.0, max_weight=0.3):
    """
    Optimize portfolio weights for a single date using predicted returns.
    For now, we use an identity covariance matrix as a placeholder.
    """

    day_df = predictions[predictions["date"] == date].copy()
    day_df = day_df.sort_values("ticker").reset_index(drop=True)

    tickers = day_df["ticker"].values
    mu = day_df["predicted_return_5"].values

    n_assets = len(tickers)

    # Placeholder risk model for now.
    # Later we will replace this with a real covariance matrix from returns.
    cov_matrix = np.eye(n_assets) * 0.0004

    weights = optimize_portfolio(
        mu=mu,
        cov_matrix=cov_matrix,
        risk_aversion=risk_aversion,
        max_weight=max_weight,
    )

    result = pd.DataFrame({
        "date": date,
        "ticker": tickers,
        "predicted_return_5": mu,
        "weight": weights,
    })

    print("\nOptimized weights for one day:")
    print(result)

    print("\nSum of weights:")
    print(result["weight"].sum())

    return result

def optimize_all_days(
    predictions,
    output_path="weights.csv",
    risk_aversion=10.0,
    max_weight=0.3,
):
    """
    Optimize portfolio weights for every date in the prediction dataset.
    """

    all_weights = []

    unique_dates = sorted(predictions["date"].unique())

    for date in unique_dates:
        one_day_weights = optimize_one_day(
            predictions=predictions,
            date=date,
            risk_aversion=risk_aversion,
            max_weight=max_weight,
        )

        all_weights.append(one_day_weights)

    weights_df = pd.concat(all_weights, axis=0, ignore_index=True)

    weights_df.to_csv(output_path, index=False)

    print("\nSaved portfolio weights to", output_path)
    print("\nWeights head:")
    print(weights_df.head())

    print("\nWeights shape:")
    print(weights_df.shape)

    return weights_df


if __name__ == "__main__":
    predictions = load_predictions()
    weights_df = optimize_all_days(predictions)