import yfinance as yf
import pandas as pd
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')

tickers = ["PAVE","JCI","TT","PWR","EME","WM","CWST","GRMN","DKS","SONY","COST","HDLMY","MLM","UFPI","ETR","IBDRY","GRID"]

# Download data
print("Downloading data...")
data = yf.download(tickers, start="2020-01-01", end="2025-12-06", auto_adjust=False, progress=False)
adj_close = data['Adj Close']

# Calculate returns (as percentage)
returns = adj_close.pct_change().dropna() * 100  # GARCH models work better with percentage returns

# Dictionary to store results
stock_data = {}

for ticker in tickers:
    print(f"\nCalculating parameters for {ticker}...")
    
    try:
        # Get returns for this ticker
        ticker_returns = returns[ticker].dropna()
        
        # Fit GARCH(1,1) model
        model = arch_model(ticker_returns, vol='Garch', p=1, q=1)
        results = model.fit(disp='off')
        
        # Extract GARCH parameters
        params = results.params
        
        # Get dividend yield from yfinance
        ticker_info = yf.Ticker(ticker)
        try:
            dividend_yield = ticker_info.info.get('dividendYield', 0)
            if dividend_yield is None:
                dividend_yield = 0
        except:
            dividend_yield = 0
        
        stock_data[ticker] = {
            "omega": round(params['omega'], 8),
            "alpha": round(params['alpha[1]'], 4),
            "beta": round(params['beta[1]'], 4),
            "annualized_volatility": round(results.conditional_volatility.mean() * (252**0.5) / 100, 4),
            "dividend_yield": round(dividend_yield, 4) if dividend_yield else 0
        }
        
        print(f"  omega: {stock_data[ticker]['omega']}")
        print(f"  alpha: {stock_data[ticker]['alpha']}")
        print(f"  beta: {stock_data[ticker]['beta']}")
        print(f"  volatility: {stock_data[ticker]['annualized_volatility']}")
        print(f"  dividend_yield: {stock_data[ticker]['dividend_yield']}")
        
    except Exception as e:
        print(f"  Error calculating parameters for {ticker}: {e}")
        stock_data[ticker] = {
            "omega": None,
            "alpha": None,
            "beta": None,
            "annualized_volatility": None,
            "dividend_yield": None
        }

# Display summary
print("\n" + "="*70)
print("STOCK PARAMETERS SUMMARY")
print("="*70)
for ticker, params in stock_data.items():
    print(f"\n{ticker}:")
    print(f"  garch_omega: {params['omega']}")
    print(f"  garch_alpha: {params['alpha']}")
    print(f"  garch_beta: {params['beta']}")
    print(f"  volatility: {params['annualized_volatility']}")
    print(f"  dividend_yield: {params['dividend_yield']}")

# Save to CSV
df = pd.DataFrame(stock_data).T
df.to_csv("stock_parameters.csv")
print("\nSaved to stock_parameters.csv")