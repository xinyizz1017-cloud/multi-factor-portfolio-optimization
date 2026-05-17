import yfinance as yf
import pandas as pd

tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "TSLA", "JPM", "V", "UNH"
]

data = yf.download(
    tickers,
    start="2018-01-01",
    end="2025-01-01",
    auto_adjust=True
)

prices = data["Close"]

print(prices.head())
print(prices.tail())
print(prices.shape)

prices.to_csv("prices.csv")