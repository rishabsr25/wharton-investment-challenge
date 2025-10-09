import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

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
            print(f"Error fetching data: {e}")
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
            if self.esg_scores is not None:
                e_score = self.esg_scores.loc['environmentScore'].values[0] if 'environmentScore' in self.esg_scores.index else 50
                s_score = self.esg_scores.loc['socialScore'].values[0] if 'socialScore' in self.esg_scores.index else 50
                g_score = self.esg_scores.loc['governanceScore'].values[0] if 'governanceScore' in self.esg_scores.index else 50
                return e_score, s_score, g_score
        except:
            pass
        # Default scores if ESG data unavailable
        return 50, 50, 50
    
    def estimate_green_capex(self):
        """Estimate Green CapEx % (proxy estimation)"""
        # This is a placeholder - in real implementation, would need specific green capex data
        # Using industry average or ESG score as proxy
        try:
            e_score, _, _ = self.get_esg_scores()
            # Convert E-score (0-100) to percentage
            return e_score / 100 * 100
        except:
            return 10  # Default 10%
    
    def calculate_safety_efficiency(self):
        """Safety & Efficiency = 0.7(E-score) + 0.3(Green CapEx %)"""
        e_score, _, _ = self.get_esg_scores()
        green_capex_pct = self.estimate_green_capex()
        
        score = 0.7 * e_score + 0.3 * green_capex_pct
        self.data['e_score'] = e_score
        self.data['green_capex_pct'] = green_capex_pct
        self.data['safety_efficiency'] = score
        return score
    
    def estimate_accessibility_mentions(self):
        """Estimate accessibility mentions (proxy from business description)"""
        # Placeholder - would need NLP analysis of reports in real implementation
        try:
            description = self.info.get('longBusinessSummary', '')
            accessibility_keywords = ['accessible', 'accessibility', 'inclusive', 'community', 'local']
            mentions = sum(1 for keyword in accessibility_keywords if keyword.lower() in description.lower())
            # Normalize to 0-100 scale
            return min(mentions * 20, 100)
        except:
            return 30  # Default score
    
    def calculate_comfort_accessibility(self):
        """Comfort & Accessibility = 0.5(S-score) + 0.5(Accessibility Mentions)"""
        _, s_score, _ = self.get_esg_scores()
        accessibility = self.estimate_accessibility_mentions()
        
        score = 0.5 * s_score + 0.5 * accessibility
        self.data['s_score'] = s_score
        self.data['accessibility_mentions'] = accessibility
        self.data['comfort_accessibility'] = score
        return score
    
    def estimate_community_investment(self):
        """Estimate Community Investment Score"""
        # Proxy using social score and CSR-related metrics
        _, s_score, _ = self.get_esg_scores()
        return s_score
    
    def estimate_csr_spending(self):
        """Estimate CSR Spending %"""
        # Placeholder - would need specific CSR data
        # Using social score as proxy
        _, s_score, _ = self.get_esg_scores()
        return s_score / 10  # Convert to percentage scale
    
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
        """
        Calculate Financial Performance Score
        Components: ROE, ROA, Profit Margin, Revenue Growth
        """
        try:
            # ROE (Return on Equity)
            roe = self.info.get('returnOnEquity', 0) * 100 if self.info.get('returnOnEquity') else 0
            
            # ROA (Return on Assets)
            roa = self.info.get('returnOnAssets', 0) * 100 if self.info.get('returnOnAssets') else 0
            
            # Profit Margin
            profit_margin = self.info.get('profitMargins', 0) * 100 if self.info.get('profitMargins') else 0
            
            # Revenue Growth
            revenue_growth = self.info.get('revenueGrowth', 0) * 100 if self.info.get('revenueGrowth') else 0
            
            # Normalize and combine (equal weights)
            # Normalize to 0-100 scale
            roe_norm = min(max(roe, 0), 50) * 2  # Cap at 50% ROE = 100 points
            roa_norm = min(max(roa, 0), 25) * 4  # Cap at 25% ROA = 100 points
            margin_norm = min(max(profit_margin, 0), 50) * 2  # Cap at 50% margin = 100 points
            growth_norm = min(max(revenue_growth + 50, 0), 100)  # Shift so 0% growth = 50 points
            
            financial_score = (roe_norm + roa_norm + margin_norm + growth_norm) / 4
            
            self.data['roe'] = roe
            self.data['roa'] = roa
            self.data['profit_margin'] = profit_margin
            self.data['revenue_growth'] = revenue_growth
            self.data['financial_performance'] = financial_score
            
            return financial_score
        except Exception as e:
            print(f"Error calculating financial performance: {e}")
            return 50  # Default middle score
    
    def calculate_community_score(self):
        """Calculate overall Community Score (average of 4 components)"""
        modernization = self.calculate_modernization()
        safety_eff = self.calculate_safety_efficiency()
        comfort_acc = self.calculate_comfort_accessibility()
        community_ready = self.calculate_community_readiness()
        
        # Normalize modernization score (can be negative) to 0-100 scale
        # Assuming -50 to +50 range for modernization
        modernization_norm = min(max(modernization + 50, 0), 100)
        
        community_score = (modernization_norm + safety_eff + comfort_acc + community_ready) / 4
        self.data['community_score'] = community_score
        return community_score
    
    def calculate_cfm(self):
        """
        Calculate CFM Score
        CFM = 0.8 * Community Score + 0.2 * Financial Performance
        """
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


# Example usage
if __name__ == "__main__":
    print("CFM Score Calculator")
    print("=" * 70)
    
    ticker = input("Enter stock ticker symbol: ").strip().upper()
    
    print(f"\nCalculating CFM score for {ticker}...")
    print("Please wait while fetching data from Yahoo Finance...\n")
    
    calculator = CFMCalculator(ticker)
    report = calculator.generate_report()
    
    print(report)
    
    # Option to calculate for another ticker
    while True:
        another = input("\nCalculate for another ticker? (y/n): ").strip().lower()
        if another == 'y':
            ticker = input("Enter stock ticker symbol: ").strip().upper()
            print(f"\nCalculating CFM score for {ticker}...")
            calculator = CFMCalculator(ticker)
            report = calculator.generate_report()
            print(report)
        else:
            print("\nThank you for using CFM Score Calculator!")
            break


