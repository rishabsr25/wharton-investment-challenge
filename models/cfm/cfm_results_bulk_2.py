import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class CFMCalculator:
    """
    Community Financial Model (CFM) Calculator
    
    CFM = 0.8 * Community Score + 0.2 * Financial Performance
    
    Community Score Components:
    1. Modernization = 0.6(CapEx Growth) + 0.4(PPE Growth)
    2. Safety & Efficiency = 0.7(E-score) + 0.3(Green CapEx %)
    3. Comfort & Accessibility = 0.5(S-score) + 0.5(Accessibility Mentions)
    4. Community Readiness = 0.6(Community Investment Score) + 0.4(CSR Spending %)
    """
    
    def __init__(self, ticker):
        self.ticker = ticker.upper()
        self.stock = yf.Ticker(self.ticker)
        self.data = {}
        
    def fetch_financial_data(self):
        """Fetch financial data from Yahoo Finance"""
        try:
            # Get financial statements
            self.financials = self.stock.financials
            self.balance_sheet = self.stock.balance_sheet
            self.cashflow = self.stock.cashflow
            
            # Get ESG scores
            try:
                self.esg_scores = self.stock.sustainability
            except:
                self.esg_scores = None
                
            # Get info
            self.info = self.stock.info
            
            return True
        except Exception as e:
            print(f"Error fetching data for {self.ticker}: {e}")
            return False
    
    def calculate_capex_growth(self):
        """Calculate Capital Expenditure Growth Rate"""
        try:
            capex = self.cashflow.loc['Capital Expenditure'].abs()
            if len(capex) >= 2:
                latest = capex.iloc[0]
                previous = capex.iloc[1]
                growth = ((latest - previous) / previous) * 100
                return min(max(growth, -100), 100)  # Cap between -100 and 100
            return 0
        except:
            return 0
    
    def calculate_ppe_growth(self):
        """Calculate Property, Plant & Equipment Growth Rate"""
        try:
            ppe = self.balance_sheet.loc['Net PPE']
            if len(ppe) >= 2:
                latest = ppe.iloc[0]
                previous = ppe.iloc[1]
                growth = ((latest - previous) / previous) * 100
                return min(max(growth, -100), 100)  # Cap between -100 and 100
            return 0
        except:
            return 0
    
    def calculate_modernization(self):
        """Modernization = 0.6(CapEx Growth) + 0.4(PPE Growth)"""
        capex_growth = self.calculate_capex_growth()
        ppe_growth = self.calculate_ppe_growth()
        
        score = 0.6 * capex_growth + 0.4 * ppe_growth
        self.data['capex_growth'] = capex_growth
        self.data['ppe_growth'] = ppe_growth
        self.data['modernization'] = score
        return score
    
    def get_esg_scores(self):
        """Get E, S, and G scores from ESG data"""
        try:
            if self.esg_scores is not None and len(self.esg_scores) > 0:
                e_score = self.esg_scores.loc['environmentScore'].values[0] if 'environmentScore' in self.esg_scores.index else 50
                s_score = self.esg_scores.loc['socialScore'].values[0] if 'socialScore' in self.esg_scores.index else 50
                g_score = self.esg_scores.loc['governanceScore'].values[0] if 'governanceScore' in self.esg_scores.index else 50
                
                # Ensure no None values
                e_score = e_score if e_score is not None else 50
                s_score = s_score if s_score is not None else 50
                g_score = g_score if g_score is not None else 50
                
                return e_score, s_score, g_score
        except:
            pass
        # Default scores if ESG data unavailable
        return 50, 50, 50
    
    def estimate_green_capex(self):
        """Estimate Green CapEx % (proxy estimation)"""
        try:
            e_score, _, _ = self.get_esg_scores()
            if e_score is not None:
                return e_score / 100 * 100
        except:
            pass
        return 10  # Default 10%
    
    def calculate_safety_efficiency(self):
        """Safety & Efficiency = 0.7(E-score) + 0.3(Green CapEx %)"""
        e_score, _, _ = self.get_esg_scores()
        green_capex_pct = self.estimate_green_capex()
        
        # Ensure values are not None
        e_score = e_score if e_score is not None else 50
        green_capex_pct = green_capex_pct if green_capex_pct is not None else 10
        
        score = 0.7 * e_score + 0.3 * green_capex_pct
        self.data['e_score'] = e_score
        self.data['green_capex_pct'] = green_capex_pct
        self.data['safety_efficiency'] = score
        return score
    
    def estimate_accessibility_mentions(self):
        """Estimate accessibility mentions (proxy from business description)"""
        try:
            description = self.info.get('longBusinessSummary', '')
            accessibility_keywords = ['accessible', 'accessibility', 'inclusive', 'community', 'local']
            mentions = sum(1 for keyword in accessibility_keywords if keyword.lower() in description.lower())
            return min(mentions * 20, 100)
        except:
            return 30  # Default score
    
    def calculate_comfort_accessibility(self):
        """Comfort & Accessibility = 0.5(S-score) + 0.5(Accessibility Mentions)"""
        _, s_score, _ = self.get_esg_scores()
        accessibility = self.estimate_accessibility_mentions()
        
        # Ensure values are not None
        s_score = s_score if s_score is not None else 50
        accessibility = accessibility if accessibility is not None else 30
        
        score = 0.5 * s_score + 0.5 * accessibility
        self.data['s_score'] = s_score
        self.data['accessibility_mentions'] = accessibility
        self.data['comfort_accessibility'] = score
        return score
    
    def estimate_community_investment(self):
        """Estimate Community Investment Score"""
        _, s_score, _ = self.get_esg_scores()
        return s_score if s_score is not None else 50
    
    def estimate_csr_spending(self):
        """Estimate CSR Spending %"""
        _, s_score, _ = self.get_esg_scores()
        s_score = s_score if s_score is not None else 50
        return s_score / 10
    
    def calculate_community_readiness(self):
        """Community Readiness = 0.6(Community Investment Score) + 0.4(CSR Spending %)"""
        community_inv = self.estimate_community_investment()
        csr_spending = self.estimate_csr_spending()
        
        score = 0.6 * community_inv + 0.4 * csr_spending
        self.data['community_investment'] = community_inv
        self.data['csr_spending_pct'] = csr_spending
        self.data['community_readiness'] = score
        return score
    
    def calculate_financial_performance(self):
        """Calculate Financial Performance Score"""
        try:
            roe = self.info.get('returnOnEquity', 0) * 100 if self.info.get('returnOnEquity') else 0
            roa = self.info.get('returnOnAssets', 0) * 100 if self.info.get('returnOnAssets') else 0
            profit_margin = self.info.get('profitMargins', 0) * 100 if self.info.get('profitMargins') else 0
            revenue_growth = self.info.get('revenueGrowth', 0) * 100 if self.info.get('revenueGrowth') else 0
            
            roe_norm = min(max(roe, 0), 50) * 2
            roa_norm = min(max(roa, 0), 25) * 4
            margin_norm = min(max(profit_margin, 0), 50) * 2
            growth_norm = min(max(revenue_growth + 50, 0), 100)
            
            financial_score = (roe_norm + roa_norm + margin_norm + growth_norm) / 4
            
            self.data['roe'] = roe
            self.data['roa'] = roa
            self.data['profit_margin'] = profit_margin
            self.data['revenue_growth'] = revenue_growth
            self.data['financial_performance'] = financial_score
            
            return financial_score
        except Exception as e:
            print(f"Error calculating financial performance for {self.ticker}: {e}")
            return 50
    
    def calculate_community_score(self):
        """Calculate overall Community Score (average of 4 components)"""
        modernization = self.calculate_modernization()
        safety_eff = self.calculate_safety_efficiency()
        comfort_acc = self.calculate_comfort_accessibility()
        community_ready = self.calculate_community_readiness()
        
        modernization_norm = min(max(modernization + 50, 0), 100)
        
        community_score = (modernization_norm + safety_eff + comfort_acc + community_ready) / 4
        self.data['community_score'] = community_score
        return community_score
    
    def calculate_cfm(self):
        """Calculate CFM Score"""
        if not self.fetch_financial_data():
            return None
        
        community_score = self.calculate_community_score()
        financial_score = self.calculate_financial_performance()
        
        cfm_score = 0.8 * community_score + 0.2 * financial_score
        self.data['cfm_score'] = cfm_score
        
        return cfm_score
    
    def generate_report(self):
        """Generate detailed CFM report"""
        cfm = self.calculate_cfm()
        
        if cfm is None:
            return f"Unable to calculate CFM for {self.ticker}"
        
        report = f"""
{'='*70}
CFM SCORE REPORT FOR {self.ticker}
{'='*70}

FINAL CFM SCORE: {cfm:.2f}/100

{'='*70}
COMMUNITY SCORE (80% weight): {self.data['community_score']:.2f}/100
{'='*70}

1. MODERNIZATION SCORE: {self.data['modernization']:.2f}
   - CapEx Growth: {self.data['capex_growth']:.2f}%
   - PPE Growth: {self.data['ppe_growth']:.2f}%

2. SAFETY & EFFICIENCY SCORE: {self.data['safety_efficiency']:.2f}/100
   - E-Score: {self.data['e_score']:.2f}/100
   - Green CapEx %: {self.data['green_capex_pct']:.2f}%

3. COMFORT & ACCESSIBILITY SCORE: {self.data['comfort_accessibility']:.2f}/100
   - S-Score: {self.data['s_score']:.2f}/100
   - Accessibility Mentions: {self.data['accessibility_mentions']:.2f}/100

4. COMMUNITY READINESS SCORE: {self.data['community_readiness']:.2f}/100
   - Community Investment Score: {self.data['community_investment']:.2f}/100
   - CSR Spending %: {self.data['csr_spending_pct']:.2f}%

{'='*70}
FINANCIAL PERFORMANCE (20% weight): {self.data['financial_performance']:.2f}/100
{'='*70}
   - ROE: {self.data['roe']:.2f}%
   - ROA: {self.data['roa']:.2f}%
   - Profit Margin: {self.data['profit_margin']:.2f}%
   - Revenue Growth: {self.data['revenue_growth']:.2f}%

{'='*70}
        """
        
        return report


def read_tickers_from_file(filename):
    """Read ticker symbols from a text file"""
    try:
        with open(filename, 'r') as f:
            content = f.read()
            # Split by whitespace and newlines, filter empty strings
            tickers = [t.strip().upper() for t in content.split() if t.strip()]
            return tickers
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None


def process_batch(tickers, output_file='cfm_results.txt'):
    """Process multiple tickers and write results to file"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(output_file, 'w') as f:
        # Write header
        f.write(f"{'='*70}\n")
        f.write(f"CFM BATCH ANALYSIS REPORT\n")
        f.write(f"Generated: {timestamp}\n")
        f.write(f"Total Tickers: {len(tickers)}\n")
        f.write(f"{'='*70}\n\n")
        
        # Summary table
        f.write(f"{'SUMMARY TABLE'}\n")
        f.write(f"{'='*70}\n")
        f.write(f"{'Ticker':<10} {'CFM Score':<12} {'Community':<12} {'Financial':<12} {'Status'}\n")
        f.write(f"{'-'*70}\n")
        
        results = []
        
        for i, ticker in enumerate(tickers, 1):
            print(f"Processing {ticker} ({i}/{len(tickers)})...")
            calculator = CFMCalculator(ticker)
            cfm = calculator.calculate_cfm()
            
            if cfm is not None:
                comm_score = calculator.data['community_score']
                fin_score = calculator.data['financial_performance']
                f.write(f"{ticker:<10} {cfm:>10.2f} {comm_score:>14.2f} {fin_score:>14.2f}   Success\n")
                results.append((ticker, calculator))
            else:
                f.write(f"{ticker:<10} {'N/A':>10} {'N/A':>14} {'N/A':>14}   Failed\n")
        
        f.write(f"{'='*70}\n\n\n")
        
        # Detailed reports for each ticker
        f.write(f"{'DETAILED REPORTS'}\n")
        f.write(f"{'='*70}\n\n")
        
        for ticker, calculator in results:
            report = calculator.generate_report()
            f.write(report)
            f.write("\n\n")
    
    print(f"\n✓ Results saved to '{output_file}'")
    print(f"Successfully processed {len(results)}/{len(tickers)} tickers")


def export_to_csv(tickers, csv_file='cfm_results.csv'):
    """Export results to CSV for easy analysis"""
    results = []
    
    for i, ticker in enumerate(tickers, 1):
        print(f"Processing {ticker} ({i}/{len(tickers)})...")
        calculator = CFMCalculator(ticker)
        cfm = calculator.calculate_cfm()
        
        if cfm is not None:
            row = {
                'Ticker': ticker,
                'CFM_Score': calculator.data['cfm_score'],
                'Community_Score': calculator.data['community_score'],
                'Financial_Score': calculator.data['financial_performance'],
                'Modernization': calculator.data['modernization'],
                'Safety_Efficiency': calculator.data['safety_efficiency'],
                'Comfort_Accessibility': calculator.data['comfort_accessibility'],
                'Community_Readiness': calculator.data['community_readiness'],
                'CapEx_Growth': calculator.data['capex_growth'],
                'PPE_Growth': calculator.data['ppe_growth'],
                'E_Score': calculator.data['e_score'],
                'S_Score': calculator.data['s_score'],
                'ROE': calculator.data['roe'],
                'ROA': calculator.data['roa'],
                'Profit_Margin': calculator.data['profit_margin'],
                'Revenue_Growth': calculator.data['revenue_growth']
            }
            results.append(row)
    
    df = pd.DataFrame(results)
    df = df.sort_values('CFM_Score', ascending=False)
    df.to_csv(csv_file, index=False)
    print(f"\n✓ CSV exported to '{csv_file}'")
    return df


if __name__ == "__main__":
    print("="*70)
    print("CFM BATCH CALCULATOR")
    print("="*70)
    print("\nOptions:")
    print("1. Process tickers from a text file")
    print("2. Enter tickers manually")
    
    choice = input("\nSelect option (1 or 2): ").strip()
    
    if choice == '1':
        filename = input("Enter the path to your ticker file (default: tickers.txt): ").strip()
        if not filename:
            filename = 'tickers.txt'
        
        tickers = read_tickers_from_file(filename)
        if tickers:
            print(f"\nFound {len(tickers)} tickers: {', '.join(tickers)}")
        else:
            print("\nNo tickers found. Exiting.")
            exit()
    
    elif choice == '2':
        ticker_input = input("\nEnter tickers separated by spaces: ").strip()
        tickers = [t.strip().upper() for t in ticker_input.split() if t.strip()]
        if not tickers:
            print("No tickers entered. Exiting.")
            exit()
    else:
        print("Invalid choice. Exiting.")
        exit()
    
    print("\nOutput options:")
    print("1. Text report only")
    print("2. CSV only")
    print("3. Both text report and CSV")
    
    output_choice = input("\nSelect output format (1, 2, or 3): ").strip()
    
    print("\nProcessing tickers...")
    print("="*70)
    
    if output_choice in ['1', '3']:
        output_file = input("\nEnter output filename for text report (default: cfm_results.txt): ").strip()
        if not output_file:
            output_file = 'cfm_results.txt'
        process_batch(tickers, output_file)
    
    if output_choice in ['2', '3']:
        csv_file = input("\nEnter output filename for CSV (default: cfm_results.csv): ").strip()
        if not csv_file:
            csv_file = 'cfm_results.csv'
        df = export_to_csv(tickers, csv_file)
        print(f"\nTop 5 by CFM Score:")
        print(df[['Ticker', 'CFM_Score', 'Community_Score', 'Financial_Score']].head())
    
    print("\n" + "="*70)
    print("Processing complete!")
    print("="*70)