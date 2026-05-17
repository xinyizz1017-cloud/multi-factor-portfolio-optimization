import pandas as pd
import numpy as np

prices = pd.read_csv("prices.csv", index_col=0, parse_dates=True)

print("Prices head:")
print(prices.head())

print("\nPrices shape:")
print(prices.shape)

returns = prices.pct_change().dropna()

print("\nReturns head:")
print(returns.head())

momentum_20 = prices.pct_change(20)

volatility_20 = returns.rolling(20).std()

ma_20 = prices.rolling(20).mean()
ma_ratio_20 = prices / ma_20 - 1

reversal_5 = -prices.pct_change(5)

future_return_5 = prices.shift(-5) / prices - 1

def stack_feature(df, name):
    return df.stack().rename(name)

features = pd.concat([
    stack_feature(momentum_20, "momentum_20"),
    stack_feature(volatility_20, "volatility_20"),
    stack_feature(ma_ratio_20, "ma_ratio_20"),
    stack_feature(reversal_5, "reversal_5"),
    stack_feature(future_return_5, "future_return_5")
], axis=1)

features.index.names = ["date", "ticker"]
features = features.reset_index()
features = features.dropna()

print("\nFeatures head:")
print(features.head())

print("\nFeatures shape:")
print(features.shape)

features.to_csv("features.csv", index=False)

print("\nSaved features.csv successfully!")