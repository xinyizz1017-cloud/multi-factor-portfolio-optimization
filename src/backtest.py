import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_backtest_data(
    weights_path="weights.csv",
    predictions_path="predictions.csv",
):
    weights = pd.read_csv(weights_path, parse_dates=["date"])
    predictions = pd.read_csv(predictions_path, parse_dates=["date"])

    print("Weights head:")
    print(weights.head())

    print("\nPredictions head:")
    print(predictions.head())

    print("\nWeights shape:")
    print(weights.shape)

    print("\nPredictions shape:")
    print(predictions.shape)

    return weights, predictions

def compute_portfolio_returns(weights, predictions, rebalance_period=5):
    """
    Compute non-overlapping portfolio returns.

    Since future_return_5 is a 5-day forward return, we only rebalance every
    5 trading days to avoid compounding overlapping 5-day returns every day.
    """

    merged = weights.merge(
        predictions[["date", "ticker", "future_return_5"]],
        on=["date", "ticker"],
        how="inner",
    )

    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)

    print("\nMerged head:")
    print(merged.head())

    print("\nMerged shape:")
    print(merged.shape)

    # Get unique trading dates
    unique_dates = sorted(merged["date"].unique())

    # Keep only every 5th date as a rebalance date
    rebalance_dates = unique_dates[::rebalance_period]

    merged = merged[merged["date"].isin(rebalance_dates)].copy()

    print("\nNumber of rebalance dates:")
    print(len(rebalance_dates))

    print("\nFirst few rebalance dates:")
    print(rebalance_dates[:5])

    # Optimized portfolio 5-day return for each rebalance date
    merged["weighted_return"] = merged["weight"] * merged["future_return_5"]

    portfolio_returns = (
        merged.groupby("date")["weighted_return"]
        .sum()
        .rename("optimized_return")
    )

    # Equal-weight 5-day benchmark return for each rebalance date
    equal_weight_returns = (
        merged.groupby("date")["future_return_5"]
        .mean()
        .rename("equal_weight_return")
    )

    backtest_returns = pd.concat(
        [portfolio_returns, equal_weight_returns],
        axis=1,
    ).reset_index()

    print("\nBacktest returns head:")
    print(backtest_returns.head())

    print("\nBacktest returns shape:")
    print(backtest_returns.shape)

    return backtest_returns

def compute_cumulative_returns(backtest_returns):
    """
    Compute cumulative returns for optimized portfolio and equal-weight benchmark.
    """

    backtest_returns = backtest_returns.copy()

    backtest_returns["optimized_cum_return"] = (
        1 + backtest_returns["optimized_return"]
    ).cumprod() - 1

    backtest_returns["equal_weight_cum_return"] = (
        1 + backtest_returns["equal_weight_return"]
    ).cumprod() - 1

    print("\nCumulative returns head:")
    print(backtest_returns.head())

    print("\nCumulative returns tail:")
    print(backtest_returns.tail())

    return backtest_returns

def max_drawdown(return_series):
    """
    Compute maximum drawdown from a return series.
    """

    cumulative = (1 + return_series).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1

    return drawdown.min()


def summarize_performance(backtest_returns, return_col):
    """
    Compute performance metrics for one return series.
    """

    returns = backtest_returns[return_col]

    cumulative_return = (1 + returns).prod() - 1

    periods_per_year = 252 / 5

    annualized_volatility = returns.std() * np.sqrt(periods_per_year)

    sharpe_ratio = returns.mean() / returns.std() * np.sqrt(periods_per_year)

    mdd = max_drawdown(returns)

    return {
        "cumulative_return": cumulative_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": mdd,
    }


def build_performance_summary(backtest_returns):
    """
    Compare optimized portfolio against equal-weight benchmark.
    """

    optimized_metrics = summarize_performance(
        backtest_returns,
        "optimized_return",
    )

    equal_weight_metrics = summarize_performance(
        backtest_returns,
        "equal_weight_return",
    )

    summary = pd.DataFrame(
        {
            "optimized_portfolio": optimized_metrics,
            "equal_weight_benchmark": equal_weight_metrics,
        }
    )

    print("\nPerformance summary:")
    print(summary)

    summary.to_csv("performance_summary.csv")

    print("\nSaved performance summary to performance_summary.csv")

    return summary

def plot_cumulative_returns(
    backtest_returns,
    output_path="cumulative_returns.png",
):
    """
    Plot cumulative returns of optimized portfolio and equal-weight benchmark.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        backtest_returns["date"],
        backtest_returns["optimized_cum_return"],
        label="Optimized Portfolio",
    )

    plt.plot(
        backtest_returns["date"],
        backtest_returns["equal_weight_cum_return"],
        label="Equal-Weight Benchmark",
    )

    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.title("Cumulative Return: Optimized Portfolio vs Equal-Weight Benchmark")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_path)
    print(f"\nSaved cumulative return plot to {output_path}")

    plt.show()

if __name__ == "__main__":
    weights, predictions = load_backtest_data()
    backtest_returns = compute_portfolio_returns(weights, predictions)
    backtest_returns = compute_cumulative_returns(backtest_returns)

    backtest_returns.to_csv("backtest_returns.csv", index=False)
    print("\nSaved backtest returns to backtest_returns.csv")

    summary = build_performance_summary(backtest_returns)
    plot_cumulative_returns(backtest_returns)