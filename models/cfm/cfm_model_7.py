import yfinance as yf
import pandas as pd
import numpy as np

class CFMCalculator:
    """
    Community Financial Model (CFM) Calculator
    CFM = 0.8 * Community Score + 0.2 * Financial Performance
    
    Supports both individual stocks and ETFs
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
    
    def calculate_capex_growth(self):
        """Calculate Capital Expenditure Growth Rate"""
        try:
            capex = self.cashflow.loc['Capital Expenditure'].abs()
            if len(capex) >= 2:
                latest, previous = capex.iloc[0], capex.iloc[1]
                growth = ((latest - previous) / previous) * 100
                return growth
            return 0
        except:
            return 0
    
    def calculate_ppe_growth(self):
        """Calculate Property, Plant & Equipment Growth Rate"""
        try:
            ppe = self.balance_sheet.loc['Net PPE']
            if len(ppe) >= 2:
                latest, previous = ppe.iloc[0], ppe.iloc[1]
                growth = ((latest - previous) / previous) * 100
                return growth
            return 0
        except:
            return 0
    
    def normalize_growth_score(self, growth_rate, sector='default'):
        """
        Normalize growth rate using industry benchmarks
        Based on S&P 500 sector percentiles
        """
        benchmarks = {
            'utilities': {'p25': -5, 'median': 2, 'p75': 8},
            'real estate': {'p25': -3, 'median': 3, 'p75': 10},
            'technology': {'p25': 5, 'median': 15, 'p75': 30},
            'default': {'p25': 0, 'median': 5, 'p75': 15}
        }
        
        b = benchmarks.get(sector.lower(), benchmarks['default'])
        
        if growth_rate <= b['p25']:
            return 35
        elif growth_rate <= b['median']:
            return 35 + (growth_rate - b['p25']) / (b['median'] - b['p25']) * 15
        elif growth_rate <= b['p75']:
            return 50 + (growth_rate - b['median']) / (b['p75'] - b['median']) * 20
        else:
            return min(100, 70 + (growth_rate - b['p75']) * 1.0)
    
    def get_industry_info(self):
        """Get industry and sector information"""
        try:
            return (self.info.get('sector', '').lower(),
                   self.info.get('industry', '').lower(),
                   self.info.get('longBusinessSummary', '').lower())
        except:
            return '', '', ''
    
    def is_renewable_energy_company(self):
        """Detect renewable/clean energy companies"""
        sector, industry, business = self.get_industry_info()
        keywords = ['renewable', 'solar', 'wind', 'clean energy', 'utilities', 
                   'electric utility', 'alternative energy']
        combined = f"{sector} {industry} {business}"
        return any(kw in combined for kw in keywords)
    
    def is_fossil_fuel_company(self):
        """Detect fossil fuel companies"""
        sector, industry, business = self.get_industry_info()
        combined = f"{sector} {industry} {business}"
        
        renewable_kw = ['renewable', 'solar', 'wind', 'clean energy', 'utilities']
        fossil_kw = ['oil & gas', 'petroleum', 'coal mining', 'oil drilling']
        
        renewable_count = sum(1 for kw in renewable_kw if kw in combined)
        fossil_count = sum(1 for kw in fossil_kw if kw in combined)
        
        if renewable_count >= 1 and fossil_count == 0:
            return False, None
        if fossil_count >= 1 and renewable_count == 0:
            return True, 'pure'
        if fossil_count > renewable_count and renewable_count > 0:
            return True, 'mixed'
        return False, None
    
    def is_harmful_industry(self):
        """Detect harmful industries"""
        sector, industry, business = self.get_industry_info()
        harmful = ['tobacco', 'weapons', 'defense contractor', 'private prison', 
                  'gambling', 'casino', 'coal mining']
        combined = f"{sector} {industry} {business}"
        
        for keyword in harmful:
            if keyword in combined:
                return True, keyword
        return False, None
    
    def get_esg_scores(self):
        """Get E, S, G scores with intelligent defaults"""
        # Check for harmful industries
        is_harmful, harmful_type = self.is_harmful_industry()
        if is_harmful:
            return 15, 15, 15
        
        # Check for fossil fuels
        is_fossil, fossil_type = self.is_fossil_fuel_company()
        if is_fossil and fossil_type == 'pure':
            return 20, 40, 40
        
        # Try to get actual ESG data
        try:
            if self.esg_scores is not None:
                e = self.esg_scores.loc['environmentScore'].values[0] if 'environmentScore' in self.esg_scores.index else None
                s = self.esg_scores.loc['socialScore'].values[0] if 'socialScore' in self.esg_scores.index else None
                g = self.esg_scores.loc['governanceScore'].values[0] if 'governanceScore' in self.esg_scores.index else None
                
                if e and s and e >= 15 and s >= 15:
                    return e, s, g if g else 65
        except:
            pass
        
        # Use intelligent defaults
        if self.is_renewable_energy_company():
            return 80, 70, 70
        return 65, 65, 65
    
    def calculate_modernization(self):
        """Modernization = 0.6(CapEx) + 0.4(PPE)"""
        capex_growth = self.calculate_capex_growth()
        ppe_growth = self.calculate_ppe_growth()
        sector = self.info.get('sector', 'default')
        
        capex_score = self.normalize_growth_score(capex_growth, sector)
        ppe_score = self.normalize_growth_score(ppe_growth, sector)
        
        score = 0.6 * capex_score + 0.4 * ppe_score
        self.data.update({
            'modernization': score,
            'capex_growth': capex_growth,
            'capex_score': capex_score
        })
        return score
    
    def calculate_safety_efficiency(self):
        """Safety & Efficiency = 0.7(E-score) + 0.3(Green CapEx)"""
        e_score, _, _ = self.get_esg_scores()
        
        # Estimate green CapEx
        if self.is_renewable_energy_company():
            green_capex = max(65, min(90, 65 + (e_score - 65) * 0.4))
        else:
            green_capex = max(20, min(80, 20 + (e_score - 40) * 1.2))
        
        score = 0.7 * e_score + 0.3 * green_capex
        self.data.update({'e_score': e_score, 'safety_efficiency': score})
        return score
    
    def calculate_comfort_accessibility(self):
        """Comfort & Accessibility = 0.5(S-score) + 0.5(Accessibility)"""
        _, s_score, _ = self.get_esg_scores()
        
        # Estimate accessibility from business description
        try:
            description = self.info.get('longBusinessSummary', '')
            keywords = ['community', 'accessible', 'inclusive', 'affordable', 
                       'diverse', 'customer', 'local']
            mentions = sum(1 for kw in keywords if kw in description.lower())
            accessibility = min(100, 50 + mentions * 5)
        except:
            accessibility = 55
        
        score = 0.5 * s_score + 0.5 * accessibility
        self.data.update({'s_score': s_score, 'comfort_accessibility': score})
        return score
    
    def calculate_community_readiness(self):
        """Community Readiness = 0.6(Investment) + 0.4(CSR)"""
        _, s_score, _ = self.get_esg_scores()
        
        # Community investment (based on S-score + mentions)
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            terms = ['community', 'social responsibility', 'philanthropy']
            boost = sum(5 for term in terms if term in description)
            community_inv = min(s_score + boost, 100)
        except:
            community_inv = s_score
        
        # CSR spending (normalize S-score to 0-100 scale)
        csr_score = s_score
        
        score = 0.6 * community_inv + 0.4 * csr_score
        self.data.update({'community_readiness': score})
        return score
    
    def calculate_financial_performance(self):
        """Calculate Financial Performance Score"""
        try:
            if self.asset_type == 'etf':
                return self.calculate_financial_etf()
            
            # Stock metrics
            roe = self.info.get('returnOnEquity', 0) * 100
            roa = self.info.get('returnOnAssets', 0) * 100
            margin = self.info.get('profitMargins', 0) * 100
            growth = self.info.get('revenueGrowth', 0) * 100
            
            roe_score = min(max((roe / 25) * 100, 0), 100) if roe > 0 else 30
            roa_score = min(max((roa / 15) * 100, 0), 100) if roa > 0 else 30
            margin_score = min(max((margin / 25) * 100, 0), 100) if margin > 0 else 30
            growth_score = min(max(((growth + 10) / 30) * 100, 0), 100)
            
            score = (roe_score + roa_score + margin_score + growth_score) / 4
            self.data['financial_performance'] = score
            return score
        except:
            return 50
    
    def calculate_financial_etf(self):
        """Calculate financial performance for ETFs"""
        try:
            expense_ratio = self.info.get('annualReportExpenseRatio', None)
            returns = (self.info.get('fiveYearAverageReturn') or 
                      self.info.get('threeYearAverageReturn') or 
                      self.info.get('ytdReturn', 0))
            
            # Score expense ratio (lower is better)
            if expense_ratio:
                exp_pct = expense_ratio * 100
                if exp_pct <= 0.20:
                    exp_score = 100
                elif exp_pct <= 0.50:
                    exp_score = 100 - ((exp_pct - 0.20) / 0.30) * 30
                else:
                    exp_score = max(20, 70 - ((exp_pct - 0.50) / 0.50) * 50)
            else:
                exp_score = 50
            
            # Score returns
            return_pct = returns * 100 if returns else 0
            return_score = min(100, max(20, 40 + (return_pct - 5) * 6))
            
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
        
        # Theme alignment (40%)
        high_align = ['clean energy', 'renewable', 'infrastructure', 'esg', 
                     'sustainable', 'social impact']
        low_align = ['oil', 'fossil', 'defense', 'weapons', 'tobacco']
        
        high_count = sum(1 for term in high_align if term in combined)
        low_count = sum(1 for term in low_align if term in combined)
        
        if low_count >= 1:
            theme_score = 30
        elif high_count >= 2:
            theme_score = 90
        elif high_count == 1:
            theme_score = 75
        else:
            theme_score = 60
        
        # ESG focus (30%)
        esg_kw = ['esg', 'sustainable', 'responsible', 'impact']
        esg_score = 85 if sum(1 for kw in esg_kw if kw in combined) >= 2 else 60
        
        # Sector alignment (30%)
        sector_score = 75 if any(s in combined for s in ['utilities', 'infrastructure', 'real estate']) else 60
        
        score = 0.4 * theme_score + 0.3 * esg_score + 0.3 * sector_score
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
        if score >= 75: return "A+ (Excellent - Strong MTWB)"
        elif score >= 70: return "A (Very Good - High MTWB)"
        elif score >= 65: return "A- (Good - Above Average)"
        elif score >= 60: return "B+ (Above Average)"
        elif score >= 55: return "B (Average)"
        elif score >= 50: return "B- (Below Average)"
        elif score >= 45: return "C+ (Weak)"
        else: return "C or below (Poor)"
    
    def generate_report(self):
        """Generate CFM report"""
        cfm = self.calculate_cfm()
        if cfm is None:
            return f"Unable to calculate CFM for {self.ticker}"
        
        report = f"""
{'='*70}
CFM REPORT: {self.ticker} ({self.asset_type.upper()})
{'='*70}

FINAL CFM SCORE: {cfm:.2f}/100 - {self.get_rating(cfm)}

{'='*70}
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
        
        # Warnings for stocks
        if self.asset_type == 'stock':
            is_harmful, harm_type = self.is_harmful_industry()
            if is_harmful:
                report += f"\n⚠️  WARNING: {harm_type.upper()} INDUSTRY\n"
            else:
                is_fossil, fossil_type = self.is_fossil_fuel_company()
                if is_fossil and fossil_type == 'pure':
                    report += "\n⚠️  WARNING: PURE FOSSIL FUEL\n"
        
        report += f"{'='*70}\n"
        return report


class CFMBatchAnalyzer:
    """Analyze multiple tickers for comparison"""
    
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
        
        # Add rankings
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)
        for rank, result in enumerate(sorted_results, 1):
            result['rank'] = rank
        
        return self.results
    
    def generate_summary(self, top_n=10):
        """Generate summary report"""
        if not self.results:
            return "No results"
        
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)
        
        report = f"\n{'='*70}\nTOP {min(top_n, len(sorted_results))} PERFORMERS\n{'='*70}\n\n"
        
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


# Main program
if __name__ == "__main__":
    print("CFM Score Calculator")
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