import yfinance as yf
import numpy as np
import pandas as pd

# --- Sub-model equations ---
def modernization(capex_growth, ppe_growth=0):
    return 0.6 * capex_growth + 0.4 * ppe_growth

def safety_efficiency(e_score, green_capex_percent):
    return 0.7 * e_score + 0.3 * green_capex_percent

def comfort_accessibility(s_score, accessibility_mentions):
    return 0.5 * s_score + 0.5 * accessibility_mentions

def community_readiness(community_investment_score, csr_spending_percent):
    return 0.6 * community_investment_score + 0.4 * csr_spending_percent

def community_score(capex_growth, ppe_growth, e_score, green_capex_percent,
                    s_score, accessibility_mentions, community_investment_score, csr_spending_percent):
    m = modernization(capex_growth, ppe_growth)
    se = safety_efficiency(e_score, green_capex_percent)
    ca = comfort_accessibility(s_score, accessibility_mentions)
    cr = community_readiness(community_investment_score, csr_spending_percent)
    return m + se + ca + cr

def financial_performance(roa, revenue_growth, operating_margin):
    return 0.5 * roa + 0.3 * revenue_growth + 0.2 * operating_margin


# --- Yahoo Finance data extraction ---
def get_capex_growth(ticker):
    """Get year-over-year CapEx growth from Yahoo Finance."""
    t = yf.Ticker(ticker)
    cf = t.cashflow  # Cash flow statement (annual)
    
    if 'Capital Expenditures' not in cf.index:
        return np.nan
    
    capex = cf.loc['Capital Expenditures'].dropna().values
    if len(capex) < 2:
        return np.nan

    # Use absolute value since CapEx is negative (outflow)
    capex_growth = (abs(capex[0]) - abs(capex[1])) / abs(capex[1])
    return capex_growth


def get_financial_metrics(ticker):
    """Auto-calculate ROA, revenue growth, and operating margin from Yahoo Finance."""
    t = yf.Ticker(ticker)
    bs = t.balance_sheet
    is_ = t.financials

    # Get recent and previous year values
    try:
        revenue = is_.loc['Total Revenue'].dropna().values
        op_income = is_.loc['Operating Income'].dropna().values
        net_income = is_.loc['Net Income'].dropna().values
        total_assets = bs.loc['Total Assets'].dropna().values

        # Calculate metrics
        revenue_growth = (revenue[0] - revenue[1]) / revenue[1] if len(revenue) >= 2 else np.nan
        operating_margin = op_income[0] / revenue[0]
        roa = net_income[0] / total_assets[0]
    except KeyError:
        revenue_growth, operating_margin, roa = np.nan, np.nan, np.nan

    return roa, revenue_growth, operating_margin


# --- Final CFM model ---
def CFM_from_ticker(ticker,
                    e_score, green_capex_percent,
                    s_score, accessibility_mentions,
                    community_investment_score, csr_spending_percent,
                    ppe_growth=0):
    
    capex_growth = get_capex_growth(ticker)
    roa, revenue_growth, operating_margin = get_financial_metrics(ticker)

    if np.isnan(capex_growth) or np.isnan(roa):
        raise ValueError(f"Not enough data available for {ticker}.")

    community_part = community_score(capex_growth, ppe_growth, e_score, green_capex_percent,
                                     s_score, accessibility_mentions, community_investment_score, csr_spending_percent)
    
    financial_part = financial_performance(roa, revenue_growth, operating_margin)
    
    cfm_total = 0.8 * community_part + 0.2 * financial_part

    return {
        "Ticker": ticker,
        "CapEx Growth": capex_growth,
        "ROA": roa,
        "Revenue Growth": revenue_growth,
        "Operating Margin": operating_margin,
        "Community Component": community_part,
        "Financial Component": financial_part,
        "CFM Score": cfm_total
    }


# --- Example run ---
result = CFM_from_ticker(
    ticker="AAPL",
    e_score=0.8,
    green_capex_percent=0.6,
    s_score=0.75,
    accessibility_mentions=0.7,
    community_investment_score=0.9,
    csr_spending_percent=0.65
)

print(pd.Series(result))


