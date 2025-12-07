import yfinance as yf
import pandas as pd

tickers = ["PAVE","JCI","TT","PWR","EME","WM","CWST","GRMN","DKS","SONY","COST","HDLMY","MLM","UFPI","ETR","IBDRY","GRID"]

# Download data with auto_adjust=False to get Adj Close column
print("Downloading data...")
data = yf.download(tickers, start="2020-01-01", end="2025-12-06", auto_adjust=False, progress=False)

# Check what columns we have
print("Available columns:", data.columns.levels[0].tolist() if hasattr(data.columns, 'levels') else data.columns.tolist())

# Extract Adj Close prices for all tickers
if 'Adj Close' in data.columns.levels[0]:
    adj_close = data['Adj Close']
else:
    # If auto_adjust was True, use 'Close' instead
    adj_close = data['Close']

# Calculate returns and correlation
returns = adj_close.pct_change().dropna()
corr_matrix = returns.corr()

# Display with better formatting
print("\nCorrelation Matrix:")
print(corr_matrix.round(2))

# Optional: Save to CSV
corr_matrix.to_csv("correlation_matrix.csv")
print("\nSaved to correlation_matrix.csv")