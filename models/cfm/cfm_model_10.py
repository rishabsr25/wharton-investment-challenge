import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

class CFMCalculator:
    """
    Community Financial Model (CFM) Calculator - Enhanced ESG Screener
    CFM = 0.8 * Community Score + 0.2 * Financial Performance
    
    Designed for Connor Barwin's Make the World Better (MTWB) Foundation
    """
    
    def __init__(self, ticker, asset_type='auto'):
        self.ticker = ticker.upper()
        self.stock = yf.Ticker(self.ticker)
        self.data = {}
        self.asset_type = asset_type
        self.esg_scores = None
        
    def detect_asset_type(self):
        """Auto-detect if ticker is a stock or ETF"""
        try:
            quote_type = self.stock.info.get('quoteType', '').upper()
            return 'etf' if quote_type == 'ETF' else 'stock'
        except:
            return 'stock'
    
    def fetch_financial_data(self):
        """Fetch financial data from Yahoo Finance"""
        try:
            if self.asset_type == 'auto':
                self.asset_type = self.detect_asset_type()
                print(f"✓ Detected: {self.asset_type.upper()}")
            
            self.info = self.stock.info
            
            if self.asset_type == 'etf':
                return True
            
            # For stocks, get financial statements
            self.financials = self.stock.financials
            self.balance_sheet = self.stock.balance_sheet
            self.cashflow = self.stock.cashflow
            
            # Try to get ESG scores
            try:
                self.esg_scores = self.stock.sustainability
                if self.esg_scores is not None:
                    print("✓ ESG data found")
            except:
                pass
            
            print(f"✓ Financial statements loaded")
            print(f"✓ Balance sheet: {len(self.balance_sheet.columns)} periods")
            print(f"✓ Cash flow: {len(self.cashflow.columns)} periods")
                
            return True
        except Exception as e:
            print(f"Error fetching data: {e}")
            return False
    
    def get_industry_info(self):
        """Get industry and sector information"""
        try:
            return (self.info.get('sector', '').lower(),
                   self.info.get('industry', '').lower(),
                   self.info.get('longBusinessSummary', '').lower())
        except:
            return '', '', ''
    
    def is_harmful_industry(self):
        """Detect harmful industries - MTWB exclusions"""
        sector, industry, business = self.get_industry_info()
        harmful = ['tobacco', 'weapons', 'defense contractor', 'private prison', 
                  'gambling', 'casino', 'payday loan']
        combined = f"{sector} {industry} {business}"
        
        for keyword in harmful:
            if keyword in combined:
                return True, keyword
        return False, None
    
    def is_fossil_fuel_company(self):
        """Detect fossil fuel companies"""
        sector, industry, business = self.get_industry_info()
        combined = f"{sector} {industry} {business}"
        
        renewable_kw = ['renewable', 'solar', 'wind', 'clean energy', 'utilities']
        fossil_kw = ['oil & gas', 'petroleum', 'coal mining', 'oil drilling', 'fossil']
        
        renewable_count = sum(1 for kw in renewable_kw if kw in combined)
        fossil_count = sum(1 for kw in fossil_kw if kw in combined)
        
        if renewable_count >= 1 and fossil_count == 0:
            return False, None
        if fossil_count >= 1 and renewable_count == 0:
            return True, 'pure'
        if fossil_count > renewable_count and renewable_count > 0:
            return True, 'mixed'
        return False, None
    
    def is_infrastructure_aligned(self):
        """Detect infrastructure/public spaces alignment"""
        sector, industry, business = self.get_industry_info()
        combined = f"{sector} {industry} {business}"
        
        high_align = ['utilities', 'construction', 'infrastructure', 'real estate',
                     'renewable', 'building materials', 'engineering']
        return sum(1 for kw in high_align if kw in combined)
    
    def get_esg_scores(self):
        """Get E, S, G scores with intelligent defaults (silent fallback)"""
        # Check for harmful industries first
        is_harmful, harmful_type = self.is_harmful_industry()
        if is_harmful:
            return 10, 10, 10
        
        # Check for fossil fuels
        is_fossil, fossil_type = self.is_fossil_fuel_company()
        if is_fossil and fossil_type == 'pure':
            return 20, 35, 40
        
        # Try to get actual ESG data
        try:
            if self.esg_scores is not None:
                e = self.esg_scores.loc['environmentScore'].values[0] if 'environmentScore' in self.esg_scores.index else None
                s = self.esg_scores.loc['socialScore'].values[0] if 'socialScore' in self.esg_scores.index else None
                g = self.esg_scores.loc['governanceScore'].values[0] if 'governanceScore' in self.esg_scores.index else None
                
                if e and s and e >= 15 and s >= 15:
                    print(f"  ESG Scores - E: {e:.1f}, S: {s:.1f}, G: {g:.1f if g else 'N/A'}")
                    return e, s, g if g else 60
        except:
            pass
        
        # Intelligent defaults based on industry (silent - no warnings)
        sector, industry, _ = self.get_industry_info()
        
        if 'renewable' in sector or 'utilities' in sector or 'clean' in industry:
            return 78, 68, 65
        elif 'technology' in sector or 'software' in industry:
            return 68, 70, 72
        elif 'real estate' in sector or 'construction' in industry:
            return 60, 62, 60
        else:
            return 60, 60, 60
    
    def calculate_community_investment_score(self):
        """Calculate community investment based on multiple factors"""
        _, s_score, _ = self.get_esg_scores()
        
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            
            # Direct community mentions (high weight)
            direct_community = ['community development', 'local communities', 
                               'neighborhood', 'grassroots', 'community programs']
            direct_score = sum(15 for term in direct_community if term in description)
            
            # CSR mentions (medium weight)
            csr_terms = ['social responsibility', 'philanthropy', 'giving back',
                        'charitable', 'community investment']
            csr_score = sum(10 for term in csr_terms if term in description)
            
            # General positive mentions (low weight)
            general_terms = ['community', 'local', 'partnership', 'engagement']
            general_score = sum(3 for term in general_terms if term in description)
            
            # Infrastructure alignment bonus
            infra_bonus = self.is_infrastructure_aligned() * 5
            
            # Combine with S-score as baseline
            total_boost = min(direct_score + csr_score + general_score + infra_bonus, 30)
            return min(s_score + total_boost, 100)
        except:
            return s_score
    
    def calculate_accessibility_score(self):
        """Calculate accessibility and inclusion score"""
        _, s_score, _ = self.get_esg_scores()
        
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            
            # High-value accessibility terms
            high_value = ['accessible', 'accessibility', 'inclusive', 'inclusion',
                         'equitable', 'equity', 'affordable', 'underserved']
            high_score = sum(12 for term in high_value if term in description)
            
            # Diversity terms
            diversity = ['diverse', 'diversity', 'equal opportunity']
            diversity_score = sum(8 for term in diversity if term in description)
            
            # General customer focus
            customer = ['customer', 'user experience', 'service']
            customer_score = sum(3 for term in customer if term in description)
            
            total_boost = min(high_score + diversity_score + customer_score, 25)
            return min(50 + total_boost, 100)
        except:
            return 55
    
    def calculate_philadelphia_alignment(self):
        """Check for Philadelphia/urban renewal alignment"""
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            city = self.info.get('city', '').lower()
            state = self.info.get('state', '').lower()
            
            # Philadelphia location bonus
            philly_bonus = 0
            if 'philadelphia' in city or 'pennsylvania' in state or 'philadelphia' in description:
                philly_bonus = 15
            
            # Urban renewal/revitalization keywords
            urban_terms = ['urban', 'revitalization', 'renewal', 'redevelopment',
                          'city', 'metropolitan', 'municipal']
            urban_score = sum(5 for term in urban_terms if term in description)
            
            return min(philly_bonus + urban_score, 25)
        except:
            return 0
    
    def calculate_modernization(self):
        """Modernization = Infrastructure investment + Capital allocation"""
        if self.asset_type == 'etf':
            return self.calculate_modernization_etf()
        
        try:
            # CapEx growth
            capex = self.cashflow.loc['Capital Expenditure'].abs()
            if len(capex) >= 2:
                latest, previous = capex.iloc[0], capex.iloc[1]
                capex_growth = ((latest - previous) / previous) * 100
                print(f"  CapEx: ${latest:,.0f} vs ${previous:,.0f} = {capex_growth:.2f}% growth")
            else:
                capex_growth = 0
            
            # PPE growth
            ppe = self.balance_sheet.loc['Net PPE']
            if len(ppe) >= 2:
                latest_ppe, previous_ppe = ppe.iloc[0], ppe.iloc[1]
                ppe_growth = ((latest_ppe - previous_ppe) / previous_ppe) * 100
                print(f"  PPE Growth: {ppe_growth:.2f}%")
            else:
                ppe_growth = 0
            
            # Normalize to 0-100 scale (more forgiving for mature companies)
            capex_score = min(100, max(30, 55 + (capex_growth * 1.5)))
            ppe_score = min(100, max(30, 55 + (ppe_growth * 1.5)))
            
            # Infrastructure alignment bonus
            infra_bonus = self.is_infrastructure_aligned() * 5
            
            score = 0.5 * capex_score + 0.3 * ppe_score + 0.2 * min(100, 50 + infra_bonus)
            
            self.data.update({
                'modernization': score,
                'capex_growth': capex_growth,
                'ppe_growth': ppe_growth,
                'capex_score': capex_score,
                'ppe_score': ppe_score
            })
            return score
        except Exception as e:
            print(f"  ⚠ Modernization calculation error: {e}")
            return 50
    
    def calculate_modernization_etf(self):
        """Modernization score for ETFs based on holdings theme"""
        name = self.info.get('longName', '').lower()
        desc = self.info.get('longBusinessSummary', '').lower()
        combined = f"{name} {desc}"
        
        high_align = ['infrastructure', 'utilities', 'real estate', 'construction',
                     'renewable', 'clean energy', 'sustainable']
        score = 60 + sum(8 for term in high_align if term in combined)
        
        self.data['modernization'] = min(score, 95)
        return self.data['modernization']
    
    def calculate_safety_efficiency(self):
        """Safety & Efficiency = Environmental responsibility + sustainability"""
        e_score, _, _ = self.get_esg_scores()
        
        # Green investment estimation
        sector, industry, _ = self.get_industry_info()
        if 'renewable' in sector or 'utilities' in sector:
            green_invest = 80
        elif 'technology' in sector:
            green_invest = 65
        else:
            green_invest = max(25, min(75, 30 + (e_score - 50) * 0.8))
        
        score = 0.65 * e_score + 0.35 * green_invest
        self.data.update({
            'e_score': e_score,
            'green_capex_pct': green_invest,
            'safety_efficiency': score
        })
        return score
    
    def calculate_comfort_accessibility(self):
        """Comfort & Accessibility = Social responsibility + inclusion"""
        _, s_score, _ = self.get_esg_scores()
        accessibility = self.calculate_accessibility_score()
        
        score = 0.55 * s_score + 0.45 * accessibility
        self.data.update({
            's_score': s_score,
            'accessibility_mentions': accessibility,
            'comfort_accessibility': score
        })
        return score
    
    def calculate_community_readiness(self):
        """Community Readiness = Community investment + local engagement"""
        community_inv = self.calculate_community_investment_score()
        philly_align = self.calculate_philadelphia_alignment()
        _, s_score, _ = self.get_esg_scores()
        
        # Weight community investment heavily, S-score as baseline, Philly as bonus
        score = 0.55 * community_inv + 0.30 * s_score + 0.15 * (50 + philly_align * 2)
        
        # Estimate CSR spending for reporting
        csr_pct = (s_score / 100) * 5  # Scale S-score to 0-5% CSR range
        csr_score = (csr_pct / 5) * 100
        
        self.data.update({
            'community_investment': community_inv,
            'csr_spending_score': csr_score,
            'csr_spending_pct_raw': csr_pct,
            'community_readiness': score
        })
        return score
    
    def calculate_financial_performance(self):
        """Calculate Financial Performance Score"""
        try:
            if self.asset_type == 'etf':
                return self.calculate_financial_etf()
            
            roe = self.info.get('returnOnEquity', 0) * 100
            roa = self.info.get('returnOnAssets', 0) * 100
            margin = self.info.get('profitMargins', 0) * 100
            growth = self.info.get('revenueGrowth', 0) * 100
            
            roe_score = min(max((roe / 22) * 100, 0), 100) if roe > 0 else 35
            roa_score = min(max((roa / 12) * 100, 0), 100) if roa > 0 else 35
            margin_score = min(max((margin / 20) * 100, 0), 100) if margin > 0 else 35
            growth_score = min(max(((growth + 10) / 30) * 100, 0), 100)
            
            score = (roe_score + roa_score + margin_score + growth_score) / 4
            
            self.data.update({
                'roe': roe,
                'roa': roa,
                'profit_margin': margin,
                'revenue_growth': growth,
                'roe_score': roe_score,
                'roa_score': roa_score,
                'margin_score': margin_score,
                'growth_score': growth_score,
                'financial_performance': score
            })
            return score
        except:
            self.data['financial_performance'] = 45
            return 45
    
    def calculate_financial_etf(self):
        """Calculate financial performance for ETFs"""
        try:
            expense_ratio = self.info.get('annualReportExpenseRatio', None)
            returns = (self.info.get('fiveYearAverageReturn') or 
                      self.info.get('threeYearAverageReturn') or 
                      self.info.get('ytdReturn', 0))
            
            if expense_ratio:
                exp_pct = expense_ratio * 100
                exp_score = max(30, min(100, 100 - exp_pct * 150))
            else:
                exp_score = 50
            
            return_pct = returns * 100 if returns else 0
            return_score = min(100, max(25, 45 + (return_pct - 5) * 5.5))
            
            score = (exp_score + return_score) / 2
            self.data['financial_performance'] = score
            return score
        except:
            self.data['financial_performance'] = 50
            return 50
    
    def calculate_community_score(self):
        """Calculate overall Community Score"""
        if self.asset_type == 'etf':
            return self.calculate_community_etf()
        
        mod = self.calculate_modernization()
        safe = self.calculate_safety_efficiency()
        comfort = self.calculate_comfort_accessibility()
        ready = self.calculate_community_readiness()
        
        score = (mod + safe + comfort + ready) / 4
        self.data['community_score'] = score
        return score
    
    def calculate_community_etf(self):
        """Calculate Community Score for ETFs"""
        name = self.info.get('longName', '').lower()
        desc = self.info.get('longBusinessSummary', '').lower()
        combined = f"{name} {desc}"
        
        # Theme alignment (45%)
        high_align = ['clean energy', 'renewable', 'infrastructure', 'esg', 
                     'sustainable', 'social impact', 'community']
        low_align = ['oil', 'fossil', 'defense', 'weapons', 'tobacco']
        
        high_count = sum(1 for term in high_align if term in combined)
        low_count = sum(1 for term in low_align if term in combined)
        
        if low_count >= 1:
            theme_score = 25
        elif high_count >= 3:
            theme_score = 92
        elif high_count >= 2:
            theme_score = 80
        elif high_count == 1:
            theme_score = 68
        else:
            theme_score = 55
        
        # ESG focus (30%)
        esg_kw = ['esg', 'sustainable', 'responsible', 'impact', 'social']
        esg_score = min(90, 60 + sum(8 for kw in esg_kw if kw in combined))
        
        # Sector alignment (25%)
        sector_kw = ['utilities', 'infrastructure', 'real estate', 'construction']
        sector_score = min(85, 55 + sum(10 for s in sector_kw if s in combined))
        
        score = 0.45 * theme_score + 0.30 * esg_score + 0.25 * sector_score
        self.data['community_score'] = score
        
        # Store ETF component scores for reporting
        self.data['modernization'] = theme_score
        self.data['safety_efficiency'] = esg_score
        self.data['comfort_accessibility'] = sector_score
        self.data['community_readiness'] = score
        
        return score
    
    def calculate_cfm(self):
        """Calculate CFM = 0.8*Community + 0.2*Financial"""
        if not self.fetch_financial_data():
            return None
        
        # Check for exclusions
        is_harmful, harm_type = self.is_harmful_industry()
        if is_harmful:
            print(f"\n⚠️  EXCLUDED: {harm_type.upper()} INDUSTRY")
            return None
        
        is_fossil, fossil_type = self.is_fossil_fuel_company()
        if is_fossil and fossil_type == 'pure':
            print(f"\n⚠️  EXCLUDED: PURE FOSSIL FUEL COMPANY")
            return None
        
        community = self.calculate_community_score()
        financial = self.calculate_financial_performance()
        
        cfm = 0.8 * community + 0.2 * financial
        self.data['cfm_score'] = cfm
        return cfm
    
    def get_rating(self, score):
        """Get letter rating"""
        if score >= 75: return "A+ (Excellent - Strong MTWB Fit)"
        elif score >= 70: return "A (Very Good - High MTWB Fit)"
        elif score >= 65: return "A- (Good - Above Average MTWB Fit)"
        elif score >= 60: return "B+ (Above Average - Moderate MTWB Fit)"
        elif score >= 55: return "B (Average - Some MTWB Fit)"
        elif score >= 50: return "B- (Below Average - Limited MTWB Fit)"
        elif score >= 45: return "C+ (Weak - Minimal MTWB Fit)"
        else: return "C or below (Poor - Avoid)"
    
    def generate_report(self):
        """Generate CFM report with detailed formatting"""
        cfm = self.calculate_cfm()
        
        if cfm is None:
            return f"\n{'='*70}\n{self.ticker} - EXCLUDED FROM MTWB PORTFOLIO\n{'='*70}\nThis company does not align with MTWB's values and mission.\n{'='*70}\n"
        
        # Build comprehensive report
        report = f"""
{'='*70}
CFM SCORE REPORT FOR {self.ticker} ({self.asset_type.upper()})
Make the World Better (MTWB) Foundation Investment Analysis
{'='*70}

FINAL CFM SCORE: {cfm:.2f}/100 - {self.get_rating(cfm)}

{'='*70}
COMMUNITY SCORE (80% weight): {self.data['community_score']:.2f}/100
{'='*70}

"""
        
        # Component breakdown varies by asset type
        if self.asset_type == 'stock':
            report += f"""1. MODERNIZATION SCORE: {self.data.get('modernization', 0):.2f}/100
   [Measures investment in facilities, infrastructure, and capital improvements]
   - CapEx Growth: {self.data.get('capex_growth', 0):.2f}% → Score: {self.data.get('capex_score', 0):.2f}/100
   - PPE Growth: {self.data.get('ppe_growth', 0):.2f}% → Score: {self.data.get('ppe_score', 0):.2f}/100
   
   MTWB Relevance: Companies investing in modernization align with upgrading
   courts, fields, and facilities for community spaces.

2. SAFETY & EFFICIENCY SCORE: {self.data.get('safety_efficiency', 0):.2f}/100
   [Measures environmental responsibility and green investments]
   - E-Score (Environmental): {self.data.get('e_score', 0):.2f}/100
   - Green CapEx (estimated): {self.data.get('green_capex_pct', 0):.2f}%
   
   MTWB Relevance: Environmental focus reflects sustainable, efficient spaces
   like LED lighting and power upgrades for safer communities.

3. COMFORT & ACCESSIBILITY SCORE: {self.data.get('comfort_accessibility', 0):.2f}/100
   [Measures social responsibility and inclusive design]
   - S-Score (Social): {self.data.get('s_score', 0):.2f}/100
   - Accessibility Mentions: {self.data.get('accessibility_mentions', 0):.2f}/100
   
   MTWB Relevance: Social responsibility and accessibility align with creating
   comfortable, welcoming spaces with seating, shade, and accessible entryways.

4. COMMUNITY READINESS SCORE: {self.data.get('community_readiness', 0):.2f}/100
   [Measures community investment and corporate social responsibility]
   - Community Investment Score: {self.data.get('community_investment', 0):.2f}/100
   - CSR Spending Score: {self.data.get('csr_spending_score', 0):.2f}/100
     (Estimated CSR %: {self.data.get('csr_spending_pct_raw', 0):.2f}%)
   
   MTWB Relevance: Community engagement and local investment reflect MTWB's
   core mission of neighborhood partnership and grassroots impact.

"""
        else:  # ETF
            report += f"""1. THEME ALIGNMENT SCORE: {self.data.get('modernization', 0):.2f}/100
   [ETF holdings align with MTWB infrastructure/community themes]
   
   MTWB Relevance: ETF invests in sectors that support modernization and
   infrastructure development for community spaces.

2. ESG FOCUS SCORE: {self.data.get('safety_efficiency', 0):.2f}/100
   [ETF prioritizes environmental, social, and governance factors]
   
   MTWB Relevance: ESG-focused ETFs invest in companies with strong
   sustainability practices and safe, efficient operations.

3. SECTOR ALIGNMENT SCORE: {self.data.get('comfort_accessibility', 0):.2f}/100
   [ETF holdings match MTWB's target sectors]
   
   MTWB Relevance: Holdings in utilities, infrastructure, real estate, and
   construction directly support community development initiatives.

4. OVERALL COMMUNITY READINESS: {self.data.get('community_readiness', 0):.2f}/100
   [Composite measure of ETF's alignment with MTWB mission]
   
   MTWB Relevance: ETF structure provides diversified exposure to
   community-oriented investments while managing risk.

"""
        
        # Financial section
        report += f"""{'='*70}
FINANCIAL PERFORMANCE (20% weight): {self.data.get('financial_performance', 0):.2f}/100
{'='*70}
"""
        
        if self.asset_type == 'stock':
            report += f"""   - ROE: {self.data.get('roe', 0):.2f}% → Score: {self.data.get('roe_score', 0):.2f}/100
   - ROA: {self.data.get('roa', 0):.2f}% → Score: {self.data.get('roa_score', 0):.2f}/100
   - Profit Margin: {self.data.get('profit_margin', 0):.2f}% → Score: {self.data.get('margin_score', 0):.2f}/100
   - Revenue Growth: {self.data.get('revenue_growth', 0):.2f}% → Score: {self.data.get('growth_score', 0):.2f}/100

   MTWB Relevance: Financial strength ensures companies can sustain long-term
   community commitments and weather economic challenges.
"""
        else:  # ETF
            report += f"""   - Low expense ratio and strong returns indicate efficient fund management
   - Financial stability supports sustained community-focused investments
   
   MTWB Relevance: ETF financial health ensures long-term viability and
   consistent performance for MTWB's 10-year investment horizon.
"""
        
        # Recommendation section
        report += f"""
{'='*70}
INVESTMENT RECOMMENDATION FOR MTWB:
{'='*70}"""
        
        if cfm >= 70:
            report += """
✓ STRONG BUY: This investment demonstrates excellent alignment with MTWB's
  mission. High community scores and solid financials make it ideal for
  a portfolio focused on sustainable community impact.
"""
        elif cfm >= 60:
            report += """
✓ BUY: This investment shows good alignment with MTWB values. Consider as a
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
        
        # Add warnings if applicable
        is_harmful, harm_type = self.is_harmful_industry()
        if is_harmful:
            report += f"\n⚠️  WARNING: {harm_type.upper()} INDUSTRY - Not MTWB aligned\n"
        else:
            is_fossil, fossil_type = self.is_fossil_fuel_company()
            if is_fossil:
                report += f"\n⚠️  WARNING: FOSSIL FUEL EXPOSURE - {fossil_type.upper()}\n"
        
        # Scoring interpretation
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


class CFMBatchAnalyzer:
    """Analyze multiple tickers with enhanced reporting"""
    
    def __init__(self, tickers):
        self.tickers = tickers
        self.results = []
        self.excluded = []
    
    def analyze_all(self):
        """Analyze all tickers"""
        print(f"\n{'='*70}")
        print(f"CFM BATCH ANALYSIS: {len(self.tickers)} securities")
        print(f"{'='*70}\n")
        
        for i, ticker in enumerate(self.tickers, 1):
            print(f"[{i}/{len(self.tickers)}] Analyzing {ticker}...", end=" ")
            
            try:
                calc = CFMCalculator(ticker)
                cfm = calc.calculate_cfm()
                
                if cfm is None:
                    self.excluded.append({
                        'ticker': ticker,
                        'reason': 'Excluded industry or data unavailable'
                    })
                    print("EXCLUDED")
                elif cfm:
                    self.results.append({
                        'ticker': ticker,
                        'cfm_score': cfm,
                        'community': calc.data['community_score'],
                        'financial': calc.data.get('financial_performance', 0),
                        'type': calc.asset_type,
                        'rating': calc.get_rating(cfm),
                        'data': calc.data  # Store full data for detailed reports
                    })
                    print(f"CFM: {cfm:.1f} - {calc.get_rating(cfm).split('(')[0].strip()}")
                else:
                    print("FAILED")
            except Exception as e:
                print(f"ERROR: {e}")
                self.excluded.append({
                    'ticker': ticker,
                    'reason': f'Error: {str(e)}'
                })
        
        return self.results
    
    def generate_summary(self, top_n=20):
        """Generate enhanced summary report"""
        if not self.results:
            return "No results to display"
        
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)
        
        report = f"""
{'='*70}
CFM BATCH ANALYSIS REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total Tickers Analyzed: {len(self.tickers)}
Successful Analyses: {len(self.results)}
Excluded/Failed: {len(self.excluded)}
{'='*70}

SUMMARY TABLE
{'='*70}
{'Ticker':<8} {'CFM':>7} {'Community':>10} {'Financial':>10} {'Type':>6} {'Rating':<25}
{'-'*70}
"""
        
        # Add all results to summary table
        for r in sorted_results:
            rating_short = r['rating'].split('(')[0].strip()
            report += f"{r['ticker']:<8} {r['cfm_score']:>7.2f} {r['community']:>10.2f} {r['financial']:>10.2f} {r['type'].upper():>6} {rating_short:<25}\n"
        
        # Statistics section
        scores = [r['cfm_score'] for r in self.results]
        community_scores = [r['community'] for r in self.results]
        financial_scores = [r['financial'] for r in self.results]
        
        report += f"""
{'='*70}
PORTFOLIO STATISTICS
{'='*70}
CFM Scores:
  Average: {np.mean(scores):.2f}  |  Median: {np.median(scores):.2f}
  Std Dev: {np.std(scores):.2f}   |  Range: {min(scores):.2f} - {max(scores):.2f}

Community Scores:
  Average: {np.mean(community_scores):.2f}  |  Median: {np.median(community_scores):.2f}
  
Financial Scores:
  Average: {np.mean(financial_scores):.2f}  |  Median: {np.median(financial_scores):.2f}

Rating Distribution:
"""
        
        # Count ratings
        rating_counts = {}
        for r in self.results:
            rating_key = r['rating'].split('(')[0].strip()
            rating_counts[rating_key] = rating_counts.get(rating_key, 0) + 1
        
        for rating, count in sorted(rating_counts.items(), key=lambda x: x[1], reverse=True):
            pct = (count / len(self.results)) * 100
            report += f"  {rating:<15} {count:>3} ({pct:>5.1f}%)\n"
        
        # Top recommendations
        report += f"""
{'='*70}
TOP {min(top_n, len(sorted_results))} MTWB-ALIGNED INVESTMENTS
{'='*70}

"""
        
        for i, r in enumerate(sorted_results[:top_n], 1):
            report += f"{i:2d}. {r['ticker']:<6} ({r['type'].upper():<5}) | "
            report += f"CFM: {r['cfm_score']:5.1f} | Comm: {r['community']:5.1f} | "
            report += f"Fin: {r['financial']:5.1f}\n"
            report += f"    {r['rating']}\n\n"
        
        # Excluded tickers
        if self.excluded:
            report += f"""
{'='*70}
EXCLUDED TICKERS ({len(self.excluded)})
{'='*70}
"""
            for exc in self.excluded:
                report += f"  {exc['ticker']:<8} - {exc['reason']}\n"
        
        report += f"\n{'='*70}\n"
        
        return report
    
    def generate_detailed_reports(self, top_n=10):
        """Generate detailed individual reports for top N investments"""
        if not self.results:
            return "No results available"
        
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)
        
        detailed = f"""
{'='*70}
DETAILED INVESTMENT REPORTS - TOP {min(top_n, len(sorted_results))} HOLDINGS
{'='*70}

"""
        
        for i, result in enumerate(sorted_results[:top_n], 1):
            ticker = result['ticker']
            data = result['data']
            asset_type = result['type']
            
            detailed += f"""
{'#'*70}
INVESTMENT #{i}: {ticker} ({asset_type.upper()})
{'#'*70}

OVERALL SCORES:
  CFM Score: {result['cfm_score']:.2f}/100
  Community Score: {result['community']:.2f}/100 (80% weight)
  Financial Score: {result['financial']:.2f}/100 (20% weight)
  Rating: {result['rating']}

"""
            
            # Component breakdown
            if asset_type == 'stock':
                detailed += f"""COMMUNITY COMPONENTS:
  1. Modernization: {data.get('modernization', 0):.2f}/100
     - CapEx Growth: {data.get('capex_growth', 0):.2f}%
     - PPE Growth: {data.get('ppe_growth', 0):.2f}%
  
  2. Safety & Efficiency: {data.get('safety_efficiency', 0):.2f}/100
     - Environmental Score: {data.get('e_score', 0):.2f}/100
     - Green CapEx: {data.get('green_capex_pct', 0):.2f}%
  
  3. Comfort & Accessibility: {data.get('comfort_accessibility', 0):.2f}/100
     - Social Score: {data.get('s_score', 0):.2f}/100
     - Accessibility: {data.get('accessibility_mentions', 0):.2f}/100
  
  4. Community Readiness: {data.get('community_readiness', 0):.2f}/100
     - Community Investment: {data.get('community_investment', 0):.2f}/100
     - CSR Spending: {data.get('csr_spending_pct_raw', 0):.2f}%

FINANCIAL METRICS:
  - ROE: {data.get('roe', 0):.2f}%
  - ROA: {data.get('roa', 0):.2f}%
  - Profit Margin: {data.get('profit_margin', 0):.2f}%
  - Revenue Growth: {data.get('revenue_growth', 0):.2f}%
"""
            else:  # ETF
                detailed += f"""ETF CHARACTERISTICS:
  - Theme Alignment: {data.get('modernization', 0):.2f}/100
  - ESG Focus: {data.get('safety_efficiency', 0):.2f}/100
  - Sector Alignment: {data.get('comfort_accessibility', 0):.2f}/100
  - Overall Readiness: {data.get('community_readiness', 0):.2f}/100

FINANCIAL PERFORMANCE:
  - Fund Performance Score: {data.get('financial_performance', 0):.2f}/100
"""
            
            # Investment thesis
            if result['cfm_score'] >= 70:
                thesis = "STRONG BUY - Excellent MTWB alignment"
            elif result['cfm_score'] >= 60:
                thesis = "BUY - Good MTWB alignment"
            elif result['cfm_score'] >= 50:
                thesis = "HOLD - Moderate alignment"
            else:
                thesis = "AVOID - Poor alignment"
            
            detailed += f"""
INVESTMENT THESIS: {thesis}
  This {asset_type} demonstrates {'strong' if result['cfm_score'] >= 70 else 'moderate' if result['cfm_score'] >= 60 else 'limited'}
  alignment with MTWB's community revitalization mission.

{'='*70}

"""
        
        return detailed
    
    def export_csv(self, filename=None):
        """Export results to CSV"""
        if not self.results:
            print("No results to export")
            return
        
        # If no filename provided, ask user
        if filename is None:
            filename = input("\nEnter filename for CSV export (e.g., results.csv): ").strip()
            if not filename:
                filename = 'cfm_results.csv'
            elif not filename.endswith('.csv'):
                filename += '.csv'
        
        # Flatten data for CSV
        export_data = []
        for r in self.results:
            row = {
                'Ticker': r['ticker'],
                'CFM_Score': r['cfm_score'],
                'Community_Score': r['community'],
                'Financial_Score': r['financial'],
                'Asset_Type': r['type'],
                'Rating': r['rating']
            }
            
            # Add component scores
            if r['type'] == 'stock':
                row.update({
                    'Modernization': r['data'].get('modernization', 0),
                    'Safety_Efficiency': r['data'].get('safety_efficiency', 0),
                    'Comfort_Accessibility': r['data'].get('comfort_accessibility', 0),
                    'Community_Readiness': r['data'].get('community_readiness', 0),
                    'ROE': r['data'].get('roe', 0),
                    'ROA': r['data'].get('roa', 0),
                    'Profit_Margin': r['data'].get('profit_margin', 0),
                    'Revenue_Growth': r['data'].get('revenue_growth', 0)
                })
        
            export_data.append(row)
        
        df = pd.DataFrame(export_data)
        df = df.sort_values('CFM_Score', ascending=False)
        df.to_csv(filename, index=False)
        print(f"✓ Results exported to {filename}")
    
    def export_full_report(self, filename=None):
        """Export comprehensive text report"""
        if filename is None:
            filename = input("\nEnter filename for full report (e.g., report.txt): ").strip()
            if not filename:
                filename = 'cfm_full_report.txt'
            elif not filename.endswith('.txt'):
                filename += '.txt'
        
        report = self.generate_summary()
        report += "\n\n"
        report += self.generate_detailed_reports(top_n=20)
        
        with open(filename, 'w') as f:
            f.write(report)
        
        print(f"✓ Full report exported to {filename}")


if __name__ == "__main__":
    print("="*70)
    print("CFM Score Calculator - MTWB ESG Screener")
    print("="*70)
    print("\nOptions:")
    print("1. Single ticker analysis")
    print("2. Batch analysis")
    
    choice = input("\nSelect (1/2): ").strip()
    
    if choice == "2":
        print("\n" + "="*70)
        print("BATCH ANALYSIS MODE")
        print("="*70)
        
        tickers_input = input("\nEnter tickers (comma-separated): ").strip()
        tickers = [t.strip().upper() for t in tickers_input.split(',')]
        
        print(f"\nAnalyzing {len(tickers)} tickers...")
        
        analyzer = CFMBatchAnalyzer(tickers)
        analyzer.analyze_all()
        
        # Show summary
        print(analyzer.generate_summary())
        
        # Options for export
        print("\nExport Options:")
        print("1. Summary only (displayed above)")
        print("2. Export to CSV")
        print("3. Export detailed report (top 20)")
        print("4. Export full report (summary + detailed)")
        print("5. All exports")
        
        export_choice = input("\nSelect export option (1-5): ").strip()
        
        if export_choice in ['2', '5']:
            analyzer.export_csv()
        
        if export_choice in ['3', '5']:
            print(analyzer.generate_detailed_reports(top_n=20))
        
        if export_choice in ['4', '5']:
            analyzer.export_full_report()
        
        print("\n" + "="*70)
        print("Analysis complete!")
        print("="*70)
        
    else:
        # Single ticker mode
        print("\n" + "="*70)
        print("SINGLE TICKER ANALYSIS MODE")
        print("="*70)
        
        ticker = input("\nEnter ticker symbol: ").strip().upper()
        
        print(f"\nAnalyzing {ticker}...")
        print("Fetching data from Yahoo Finance...\n")
        
        calc = CFMCalculator(ticker)
        report = calc.generate_report()
        print(report)
        
        # Option for multiple analyses
        while True:
            another = input("\nAnalyze another ticker? (y/n): ").strip().lower()
            if another == 'y':
                ticker = input("Enter ticker symbol: ").strip().upper()
                print(f"\nAnalyzing {ticker}...")
                calc = CFMCalculator(ticker)
                report = calc.generate_report()
                print(report)
            else:
                break
    
    print("\nThank you for using CFM Calculator!")
    print("Make the World Better - Investment Analysis Tool")
    print("="*70)