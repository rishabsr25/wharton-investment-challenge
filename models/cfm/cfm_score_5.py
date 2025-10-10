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
                if self.esg_scores is not None:
                    print("✓ ESG data found")
                else:
                    print("⚠ ESG data not available - using defaults")
            except:
                self.esg_scores = None
                print("⚠ ESG data not available - using defaults")
                
            # Get info
            self.info = self.stock.info
            
            # Debug: Print what data we found
            print(f"✓ Financial statements loaded")
            print(f"✓ Balance sheet: {len(self.balance_sheet.columns)} periods")
            print(f"✓ Cash flow: {len(self.cashflow.columns)} periods")
            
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
                print(f"  CapEx: ${latest:,.0f} vs ${previous:,.0f} = {growth:.2f}% growth")
                return growth
            print("  ⚠ Not enough CapEx data")
            return 0
        except Exception as e:
            print(f"  ⚠ CapEx error: {e}")
            return 0
    
    def calculate_ppe_growth(self):
        """Calculate Property, Plant & Equipment Growth Rate"""
        try:
            ppe = self.balance_sheet.loc['Net PPE']
            if len(ppe) >= 2:
                latest = ppe.iloc[0]
                previous = ppe.iloc[1]
                growth = ((latest - previous) / previous) * 100
                return growth
            return 0
        except:
            return 0
    
    def normalize_growth_score(self, growth_rate):
        """
        Normalize growth rate to 0-100 scale
        Mature companies: Small declines are acceptable
        -15% or below = 20 points (not zero - company still investing)
        -10% = 35 points
        -5% = 45 points
        0% = 55 points (maintaining is decent)
        +5% = 65 points
        +10% = 75 points
        +20% = 90 points
        +30% or above = 100 points
        """
        if growth_rate <= -15:
            return 20  # Still investing, just less
        elif growth_rate >= 30:
            return 100
        else:
            # Better curve that's more forgiving of small negatives
            # Maps -15 to 20, 0 to 55, 30 to 100
            return max(20, min(100, 55 + (growth_rate * 1.5)))
    
    def calculate_modernization(self):
        """Modernization = 0.6(CapEx Growth) + 0.4(PPE Growth)"""
        capex_growth = self.calculate_capex_growth()
        ppe_growth = self.calculate_ppe_growth()
        
        # Normalize each growth rate to 0-100
        capex_score = self.normalize_growth_score(capex_growth)
        ppe_score = self.normalize_growth_score(ppe_growth)
        
        score = 0.6 * capex_score + 0.4 * ppe_score
        
        self.data['capex_growth'] = capex_growth
        self.data['ppe_growth'] = ppe_growth
        self.data['capex_score'] = capex_score
        self.data['ppe_score'] = ppe_score
        self.data['modernization'] = score
        return score
    
    def get_industry_info(self):
        """Get industry and sector information"""
        try:
            sector = self.info.get('sector', '').lower()
            industry = self.info.get('industry', '').lower()
            business = self.info.get('longBusinessSummary', '').lower()
            return sector, industry, business
        except:
            return '', '', ''
    
    def is_renewable_energy_company(self):
        """Detect if company is in renewable/clean energy"""
        sector, industry, business = self.get_industry_info()
        
        renewable_keywords = [
            'renewable', 'solar', 'wind', 'clean energy', 'sustainable energy',
            'green energy', 'utilities', 'electric', 'power generation'
        ]
        
        # Check sector, industry, and business description
        combined = f"{sector} {industry} {business}"
        return any(keyword in combined for keyword in renewable_keywords)
    
    def is_fossil_fuel_company(self):
        """Detect if company is in fossil fuels (oil, gas, coal)"""
        sector, industry, business = self.get_industry_info()
        
        fossil_keywords = [
            'oil', 'gas', 'petroleum', 'coal', 'fossil fuel', 'energy exploration',
            'oil & gas', 'drilling', 'refining', 'natural gas'
        ]
        
        combined = f"{sector} {industry} {business}".lower()
        return any(keyword in combined for keyword in fossil_keywords)
    
    def is_harmful_industry(self):
        """Detect industries harmful to community/environment"""
        sector, industry, business = self.get_industry_info()
        
        harmful_keywords = [
            'tobacco', 'cigarette', 'weapons', 'defense contractor', 'arms',
            'private prison', 'gambling', 'casino', 'predatory lending',
            'payday loan', 'coal mining'
        ]
        
        combined = f"{sector} {industry} {business}".lower()
        is_harmful = any(keyword in combined for keyword in harmful_keywords)
        
        if is_harmful:
            for keyword in harmful_keywords:
                if keyword in combined:
                    return True, keyword
        return False, None
    
    def is_tech_company(self):
        """Detect if company is in tech"""
        sector, industry, business = self.get_industry_info()
        return 'technology' in sector or 'software' in industry or 'tech' in industry
    
    def get_esg_scores(self):
        """Get E, S, and G scores from ESG data with intelligent defaults"""
        
        # First, try to get ESG data
        raw_e, raw_s, raw_g = None, None, None
        try:
            if self.esg_scores is not None:
                raw_e = self.esg_scores.loc['environmentScore'].values[0] if 'environmentScore' in self.esg_scores.index else None
                raw_s = self.esg_scores.loc['socialScore'].values[0] if 'socialScore' in self.esg_scores.index else None
                raw_g = self.esg_scores.loc['governanceScore'].values[0] if 'governanceScore' in self.esg_scores.index else None
        except:
            pass
        
        # Check if ESG data looks valid (should be in 0-100 range, typically 20-90)
        esg_valid = False
        if raw_e is not None and raw_s is not None:
            if raw_e >= 15 and raw_s >= 15:  # Reasonable minimum threshold
                esg_valid = True
                print(f"  ESG Scores - E: {raw_e:.1f}, S: {raw_s:.1f}, G: {raw_g:.1f if raw_g else 'N/A'}")
        
        # If ESG data is invalid or missing, use intelligent industry-based defaults
        if not esg_valid:
            print(f"  ⚠ ESG data invalid or missing")
            
            # Determine appropriate defaults based on industry
            if self.is_renewable_energy_company():
                print(f"  Detected: Renewable Energy/Utilities - Using high environmental defaults")
                return 80, 70, 70  # High E-score for renewable energy
            elif self.is_tech_company():
                print(f"  Detected: Technology - Using moderate-high defaults")
                return 70, 70, 75  # Tech companies typically score well
            else:
                print(f"  Using standard defaults for established public company")
                return 65, 65, 65
        
        return raw_e, raw_s, raw_g if raw_g else 65
    
    def estimate_green_capex(self):
        """Estimate Green CapEx % (proxy estimation)"""
        try:
            e_score, _, _ = self.get_esg_scores()
            
            # Special handling for renewable energy companies
            if self.is_renewable_energy_company():
                # Renewable energy companies should have very high green capex
                green_pct = 70 + (e_score - 70) * 0.3  # 70-85% range
                return max(70, min(95, green_pct))
            
            # For other companies, scale based on E-score
            # E-score of 40 = 20% green capex, 65 = 50%, 80+ = 70%
            green_pct = 20 + (e_score - 40) * 1.2
            return max(20, min(80, green_pct))
        except:
            return 45  # Default 45%
    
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
        try:
            description = self.info.get('longBusinessSummary', '')
            accessibility_keywords = [
                'accessible', 'accessibility', 'inclusive', 'inclusion',
                'community', 'communities', 'local', 'affordable',
                'diverse', 'diversity', 'equitable', 'equity',
                'customer', 'customers', 'user', 'experience'
            ]
            mentions = sum(1 for keyword in accessibility_keywords if keyword.lower() in description.lower())
            # Normalize: 0 mentions = 50, 3 mentions = 65, 6 mentions = 80, 9+ mentions = 100
            if mentions == 0:
                return 50
            elif mentions <= 3:
                return 50 + (mentions * 5)
            elif mentions <= 6:
                return 65 + ((mentions - 3) * 5)
            else:
                return min(80 + ((mentions - 6) * 5), 100)
        except:
            return 55  # Default score
    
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
        # Use S-score as primary indicator
        _, s_score, _ = self.get_esg_scores()
        
        # Boost score if company mentions community in description
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            community_terms = ['community', 'social responsibility', 'giving back', 'philanthropy', 'charitable']
            boost = sum(5 for term in community_terms if term in description)
            return min(s_score + boost, 100)
        except:
            return s_score
    
    def estimate_csr_spending(self):
        """Estimate CSR Spending % - normalized to 0-100 scale"""
        # Using social score as proxy, but scaling appropriately
        # Assume good companies spend 1-5% on CSR
        # S-score of 50 = 2% CSR = 40 points
        # S-score of 80 = 4% CSR = 80 points
        _, s_score, _ = self.get_esg_scores()
        
        # Convert S-score to CSR percentage (0-5%)
        csr_pct = (s_score / 100) * 5
        
        # Convert to 0-100 scale (5% CSR = 100 points)
        csr_score = (csr_pct / 5) * 100
        
        self.data['csr_spending_pct_raw'] = csr_pct
        return csr_score
    
    def calculate_community_readiness(self):
        """Community Readiness = 0.6(Community Investment Score) + 0.4(CSR Spending %)"""
        community_inv = self.estimate_community_investment()
        csr_spending = self.estimate_csr_spending()
        
        score = 0.6 * community_inv + 0.4 * csr_spending
        self.data['community_investment'] = community_inv
        self.data['csr_spending_score'] = csr_spending
        self.data['community_readiness'] = score
        return score
    
    def calculate_financial_performance(self):
        """
        Calculate Financial Performance Score
        Components: ROE, ROA, Profit Margin, Revenue Growth
        """
        try:
            # ROE (Return on Equity) - normalize to 0-100
            roe = self.info.get('returnOnEquity', 0) * 100 if self.info.get('returnOnEquity') else 0
            # Good: 15%+ = 75+, Excellent: 25%+ = 100
            roe_score = min(max((roe / 25) * 100, 0), 100) if roe > 0 else 30
            
            # ROA (Return on Assets) - normalize to 0-100
            roa = self.info.get('returnOnAssets', 0) * 100 if self.info.get('returnOnAssets') else 0
            # Good: 8%+ = 80, Excellent: 15%+ = 100
            roa_score = min(max((roa / 15) * 100, 0), 100) if roa > 0 else 30
            
            # Profit Margin - normalize to 0-100
            profit_margin = self.info.get('profitMargins', 0) * 100 if self.info.get('profitMargins') else 0
            # Good: 15%+ = 75, Excellent: 25%+ = 100
            margin_score = min(max((profit_margin / 25) * 100, 0), 100) if profit_margin > 0 else 30
            
            # Revenue Growth - normalize to 0-100
            revenue_growth = self.info.get('revenueGrowth', 0) * 100 if self.info.get('revenueGrowth') else 0
            # -10% = 0, 0% = 50, 10% = 75, 20%+ = 100
            growth_score = min(max(((revenue_growth + 10) / 30) * 100, 0), 100)
            
            # Weighted average (equal weights)
            financial_score = (roe_score + roa_score + margin_score + growth_score) / 4
            
            self.data['roe'] = roe
            self.data['roa'] = roa
            self.data['profit_margin'] = profit_margin
            self.data['revenue_growth'] = revenue_growth
            self.data['roe_score'] = roe_score
            self.data['roa_score'] = roa_score
            self.data['margin_score'] = margin_score
            self.data['growth_score'] = growth_score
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
        
        # All components are now on 0-100 scale
        community_score = (modernization + safety_eff + comfort_acc + community_ready) / 4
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
    
    def get_rating(self, score):
        """Get letter rating based on score - calibrated for MTWB investment criteria"""
        if score >= 75:
            return "A+ (Excellent - Strong MTWB Alignment)"
        elif score >= 70:
            return "A (Very Good - High MTWB Alignment)"
        elif score >= 65:
            return "A- (Good - Above Average MTWB Alignment)"
        elif score >= 60:
            return "B+ (Above Average - Moderate MTWB Alignment)"
        elif score >= 55:
            return "B (Average - Some MTWB Alignment)"
        elif score >= 50:
            return "B- (Below Average - Limited MTWB Alignment)"
        elif score >= 45:
            return "C+ (Weak - Minimal MTWB Alignment)"
        else:
            return "C or below (Poor - Not Recommended for MTWB)"
    
    def generate_report(self):
        """Generate detailed CFM report"""
        cfm = self.calculate_cfm()
        
        if cfm is None:
            return f"Unable to calculate CFM for {self.ticker}"
        
        report = f"""
{'='*70}
CFM SCORE REPORT FOR {self.ticker}
Make the World Better (MTWB) Foundation Investment Analysis
{'='*70}

FINAL CFM SCORE: {cfm:.2f}/100 - {self.get_rating(cfm)}

{'='*70}
COMMUNITY SCORE (80% weight): {self.data['community_score']:.2f}/100
{'='*70}

1. MODERNIZATION SCORE: {self.data['modernization']:.2f}/100
   [Measures investment in facilities, infrastructure, and capital improvements]
   - CapEx Growth: {self.data['capex_growth']:.2f}% → Score: {self.data['capex_score']:.2f}/100
   - PPE Growth: {self.data['ppe_growth']:.2f}% → Score: {self.data['ppe_score']:.2f}/100
   
   MTWB Relevance: Companies investing in modernization align with upgrading
   courts, fields, and facilities for community spaces.

2. SAFETY & EFFICIENCY SCORE: {self.data['safety_efficiency']:.2f}/100
   [Measures environmental responsibility and green investments]
   - E-Score (Environmental): {self.data['e_score']:.2f}/100
   - Green CapEx (estimated): {self.data['green_capex_pct']:.2f}%
   
   MTWB Relevance: Environmental focus reflects sustainable, efficient spaces
   like LED lighting and power upgrades for safer communities.

3. COMFORT & ACCESSIBILITY SCORE: {self.data['comfort_accessibility']:.2f}/100
   [Measures social responsibility and inclusive design]
   - S-Score (Social): {self.data['s_score']:.2f}/100
   - Accessibility Mentions: {self.data['accessibility_mentions']:.2f}/100
   
   MTWB Relevance: Social responsibility and accessibility align with creating
   comfortable, welcoming spaces with seating, shade, and accessible entryways.

4. COMMUNITY READINESS SCORE: {self.data['community_readiness']:.2f}/100
   [Measures community investment and corporate social responsibility]
   - Community Investment Score: {self.data['community_investment']:.2f}/100
   - CSR Spending Score: {self.data['csr_spending_score']:.2f}/100
     (Estimated CSR %: {self.data.get('csr_spending_pct_raw', 0):.2f}%)
   
   MTWB Relevance: Community engagement and local investment reflect MTWB's
   core mission of neighborhood partnership and grassroots impact.

{'='*70}
FINANCIAL PERFORMANCE (20% weight): {self.data['financial_performance']:.2f}/100
{'='*70}
   - ROE: {self.data['roe']:.2f}% → Score: {self.data['roe_score']:.2f}/100
   - ROA: {self.data['roa']:.2f}% → Score: {self.data['roa_score']:.2f}/100
   - Profit Margin: {self.data['profit_margin']:.2f}% → Score: {self.data['margin_score']:.2f}/100
   - Revenue Growth: {self.data['revenue_growth']:.2f}% → Score: {self.data['growth_score']:.2f}/100

   MTWB Relevance: Financial strength ensures companies can sustain long-term
   community commitments and weather economic challenges.

{'='*70}
INVESTMENT RECOMMENDATION FOR MTWB:
{'='*70}"""

        # Add recommendation based on score
        if cfm >= 70:
            report += """
✓ STRONG BUY: This company demonstrates excellent alignment with MTWB's
  mission. High community scores and solid financials make it ideal for
  a portfolio focused on sustainable community impact.
"""
        elif cfm >= 60:
            report += """
✓ BUY: This company shows good alignment with MTWB values. Consider as a
  core holding, though monitor community metrics for continued alignment.
"""
        elif cfm >= 50:
            report += """
○ HOLD/CONSIDER: Moderate alignment. May be suitable as a diversification
  play, but should not be a primary holding for MTWB's mission-driven portfolio.
"""
        else:
            report += """
✗ AVOID: Limited alignment with MTWB's community-focused mission. Consider
  alternatives with stronger community investment and ESG profiles.
"""

        report += f"""
{'='*70}
SCORING INTERPRETATION:
- 75+: Excellent community impact + strong financials (Top tier for MTWB)
- 65-74: Strong community focus with solid returns (Good for MTWB)
- 55-64: Balanced but moderate community alignment (Acceptable)
- 50-54: Limited community alignment (Use sparingly)
- Below 50: Poor fit for MTWB's mission (Avoid)

Note: This model prioritizes community impact (80%) over pure financial
returns (20%), reflecting MTWB's mission to make lasting community change.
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


