import yfinance as yf
import pandas as pd
import numpy as np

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
        """Get E, S, G scores with intelligent defaults"""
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
                    return e, s, g if g else 60
        except:
            pass
        
        # Intelligent defaults based on industry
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
            else:
                capex_growth = 0
            
            # PPE growth
            ppe = self.balance_sheet.loc['Net PPE']
            if len(ppe) >= 2:
                latest_ppe, previous_ppe = ppe.iloc[0], ppe.iloc[1]
                ppe_growth = ((latest_ppe - previous_ppe) / previous_ppe) * 100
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
                'ppe_growth': ppe_growth
            })
            return score
        except:
            return 50
    
    def calculate_modernization_etf(self):
        """Modernization score for ETFs based on holdings theme"""
        name = self.info.get('longName', '').lower()
        desc = self.info.get('longBusinessSummary', '').lower()
        combined = f"{name} {desc}"
        
        high_align = ['infrastructure', 'utilities', 'real estate', 'construction',
                     'renewable', 'clean energy', 'sustainable']
        score = 60 + sum(8 for term in high_align if term in combined)
        return min(score, 95)
    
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
        self.data.update({'e_score': e_score, 'safety_efficiency': score})
        return score
    
    def calculate_comfort_accessibility(self):
        """Comfort & Accessibility = Social responsibility + inclusion"""
        _, s_score, _ = self.get_esg_scores()
        accessibility = self.calculate_accessibility_score()
        
        score = 0.55 * s_score + 0.45 * accessibility
        self.data.update({'s_score': s_score, 'comfort_accessibility': score})
        return score
    
    def calculate_community_readiness(self):
        """Community Readiness = Community investment + local engagement"""
        community_inv = self.calculate_community_investment_score()
        philly_align = self.calculate_philadelphia_alignment()
        _, s_score, _ = self.get_esg_scores()
        
        # Weight community investment heavily, S-score as baseline, Philly as bonus
        score = 0.55 * community_inv + 0.30 * s_score + 0.15 * (50 + philly_align * 2)
        self.data['community_readiness'] = score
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
            self.data['financial_performance'] = score
            return score
        except:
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
            
            return (exp_score + return_score) / 2
        except:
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
        return score
    
    def calculate_cfm(self):
        """Calculate CFM = 0.8*Community + 0.2*Financial"""
        if not self.fetch_financial_data():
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
        elif score >= 65: return "A- (Good - Above Average)"
        elif score >= 60: return "B+ (Above Average)"
        elif score >= 55: return "B (Average)"
        elif score >= 50: return "B- (Below Average)"
        elif score >= 45: return "C+ (Weak)"
        else: return "C or below (Poor - Avoid)"
    
    def generate_report(self):
        """Generate CFM report"""
        cfm = self.calculate_cfm()
        if cfm is None:
            return f"Unable to calculate CFM for {self.ticker}"
        
        report = f"""
{'='*70}
CFM REPORT: {self.ticker} ({self.asset_type.upper()})
Make the World Better Foundation - ESG Alignment Analysis
{'='*70}

FINAL CFM SCORE: {cfm:.2f}/100 - {self.get_rating(cfm)}

COMMUNITY SCORE (80%): {self.data['community_score']:.2f}/100
FINANCIAL SCORE (20%): {self.data.get('financial_performance', 0):.2f}/100
{'='*70}

RECOMMENDATION:
"""
        if cfm >= 70:
            report += "✓ STRONG BUY - Excellent MTWB alignment\n"
        elif cfm >= 60:
            report += "✓ BUY - Good MTWB alignment\n"
        elif cfm >= 50:
            report += "○ HOLD - Moderate alignment\n"
        else:
            report += "✗ AVOID - Poor alignment\n"
        
        # Warnings
        is_harmful, harm_type = self.is_harmful_industry()
        if is_harmful:
            report += f"\n⚠️  WARNING: {harm_type.upper()} INDUSTRY - Not MTWB aligned\n"
        else:
            is_fossil, fossil_type = self.is_fossil_fuel_company()
            if is_fossil and fossil_type == 'pure':
                report += "\n⚠️  WARNING: FOSSIL FUEL COMPANY - Limited ESG alignment\n"
        
        report += f"{'='*70}\n"
        return report


class CFMBatchAnalyzer:
    """Analyze multiple tickers"""
    
    def __init__(self, tickers):
        self.tickers = tickers
        self.results = []
    
    def analyze_all(self):
        """Analyze all tickers"""
        print(f"\n{'='*70}")
        print(f"CFM BATCH ANALYSIS: {len(self.tickers)} securities")
        print(f"{'='*70}\n")
        
        for i, ticker in enumerate(self.tickers, 1):
            print(f"[{i}/{len(self.tickers)}] {ticker}...", end=" ")
            
            try:
                calc = CFMCalculator(ticker)
                cfm = calc.calculate_cfm()
                
                if cfm:
                    self.results.append({
                        'ticker': ticker,
                        'cfm_score': cfm,
                        'community': calc.data['community_score'],
                        'financial': calc.data.get('financial_performance', 0),
                        'type': calc.asset_type
                    })
                    print(f"CFM: {cfm:.1f}")
                else:
                    print("FAILED")
            except Exception as e:
                print(f"ERROR: {e}")
        
        return self.results
    
    def generate_summary(self, top_n=10):
        """Generate summary report"""
        if not self.results:
            return "No results"
        
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)
        
        report = f"\n{'='*70}\nTOP {min(top_n, len(sorted_results))} MTWB-ALIGNED INVESTMENTS\n{'='*70}\n\n"
        
        for i, r in enumerate(sorted_results[:top_n], 1):
            report += f"{i:2d}. {r['ticker']:6s} ({r['type'].upper():5s}) | "
            report += f"CFM: {r['cfm_score']:5.1f} | Comm: {r['community']:5.1f} | "
            report += f"Fin: {r['financial']:5.1f}\n"
        
        scores = [r['cfm_score'] for r in self.results]
        report += f"\n{'='*70}\nSTATISTICS\n{'='*70}\n"
        report += f"Average: {np.mean(scores):.2f} | Median: {np.median(scores):.2f}\n"
        report += f"Std Dev: {np.std(scores):.2f} | Range: {min(scores):.2f}-{max(scores):.2f}\n"
        report += f"{'='*70}\n"
        
        return report
    
    def export_csv(self, filename='cfm_results.csv'):
        """Export to CSV"""
        if not self.results:
            return
        df = pd.DataFrame(self.results)
        df = df.sort_values('cfm_score', ascending=False)
        df.to_csv(filename, index=False)
        print(f"✓ Exported to {filename}")


if __name__ == "__main__":
    print("CFM Score Calculator - MTWB ESG Screener")
    print("="*70)
    print("\n1. Single ticker\n2. Batch analysis")
    
    choice = input("\nSelect (1/2): ").strip()
    
    if choice == "2":
        tickers_input = input("\nEnter tickers (comma-separated): ").strip()
        tickers = [t.strip().upper() for t in tickers_input.split(',')]
        
        analyzer = CFMBatchAnalyzer(tickers)
        analyzer.analyze_all()
        print(analyzer.generate_summary())
        
        if input("\nExport to CSV? (y/n): ").lower() == 'y':
            analyzer.export_csv()
    else:
        ticker = input("\nEnter ticker: ").strip().upper()
        calc = CFMCalculator(ticker)
        print(calc.generate_report())
        
        while input("\nAnother? (y/n): ").lower() == 'y':
            ticker = input("Enter ticker: ").strip().upper()
            calc = CFMCalculator(ticker)
            print(calc.generate_report())
    
    print("\nThank you for using CFM Calculator!")