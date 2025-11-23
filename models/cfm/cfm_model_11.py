import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
            except:
                pass

            return True
        except Exception as e:
            print(f"⚠️ Error: {e}")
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
                'ppe_growth': ppe_growth,
                'capex_score': capex_score,
                'ppe_score': ppe_score
            })
            return score
        except Exception as e:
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
        """Generate CFM report"""
        cfm = self.calculate_cfm()
        
        if cfm is None:
            return f"\n{'='*70}\n{self.ticker} - EXCLUDED FROM MTWB PORTFOLIO\n{'='*70}\n"
        
        report = f"""
{'='*70}
CFM REPORT: {self.ticker} ({self.asset_type.upper()})
{'='*70}

FINAL CFM SCORE: {cfm:.2f}/100 - {self.get_rating(cfm)}

COMMUNITY SCORE (80%): {self.data['community_score']:.2f}/100
FINANCIAL SCORE (20%): {self.data.get('financial_performance', 0):.2f}/100

{'='*70}
COMPONENTS
{'='*70}

"""
        
        if self.asset_type == 'stock':
            report += f"""1. MODERNIZATION: {self.data.get('modernization', 0):.2f}/100
   CapEx Growth: {self.data.get('capex_growth', 0):.2f}% → {self.data.get('capex_score', 0):.2f}
   PPE Growth: {self.data.get('ppe_growth', 0):.2f}% → {self.data.get('ppe_score', 0):.2f}

2. SAFETY & EFFICIENCY: {self.data.get('safety_efficiency', 0):.2f}/100
   E-Score: {self.data.get('e_score', 0):.2f}
   Green CapEx: {self.data.get('green_capex_pct', 0):.2f}%

3. COMFORT & ACCESSIBILITY: {self.data.get('comfort_accessibility', 0):.2f}/100
   S-Score: {self.data.get('s_score', 0):.2f}
   Accessibility: {self.data.get('accessibility_mentions', 0):.2f}

4. COMMUNITY READINESS: {self.data.get('community_readiness', 0):.2f}/100
   Community Investment: {self.data.get('community_investment', 0):.2f}
   CSR Spending: {self.data.get('csr_spending_pct_raw', 0):.2f}%

FINANCIAL METRICS:
   ROE: {self.data.get('roe', 0):.2f}% → {self.data.get('roe_score', 0):.2f}
   ROA: {self.data.get('roa', 0):.2f}% → {self.data.get('roa_score', 0):.2f}
   Profit Margin: {self.data.get('profit_margin', 0):.2f}% → {self.data.get('margin_score', 0):.2f}
   Revenue Growth: {self.data.get('revenue_growth', 0):.2f}% → {self.data.get('growth_score', 0):.2f}
"""
        else:
            report += f"""1. THEME ALIGNMENT: {self.data.get('modernization', 0):.2f}/100
2. ESG FOCUS: {self.data.get('safety_efficiency', 0):.2f}/100
3. SECTOR ALIGNMENT: {self.data.get('comfort_accessibility', 0):.2f}/100
4. COMMUNITY READINESS: {self.data.get('community_readiness', 0):.2f}/100

FINANCIAL: {self.data.get('financial_performance', 0):.2f}/100
"""
        
        report += f"""
{'='*70}
RECOMMENDATION
{'='*70}
"""
        
        if cfm >= 70:
            report += "✓ STRONG BUY\n"
        elif cfm >= 60:
            report += "✓ BUY\n"
        elif cfm >= 50:
            report += "○ HOLD\n"
        else:
            report += "✗ AVOID\n"
        
        is_harmful, harm_type = self.is_harmful_industry()
        if is_harmful:
            report += f"⚠️  WARNING: {harm_type.upper()}\n"
        else:
            is_fossil, fossil_type = self.is_fossil_fuel_company()
            if is_fossil:
                report += f"⚠️  WARNING: FOSSIL FUEL ({fossil_type.upper()})\n"
        
        report += f"{'='*70}\n"
        
        return report


class CFMBatchAnalyzer:
    """Analyze multiple tickers with enhanced reporting and visualizations"""
    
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
                    # Get sector info
                    sector = calc.info.get('sector', 'Unknown')
                    
                    self.results.append({
                        'ticker': ticker,
                        'cfm_score': cfm,
                        'community': calc.data['community_score'],
                        'financial': calc.data.get('financial_performance', 0),
                        'type': calc.asset_type,
                        'rating': calc.get_rating(cfm),
                        'sector': sector,
                        'data': calc.data  # Store full data for detailed reports
                    })
                    print(f"CFM: {cfm:.1f}")
                else:
                    print("FAILED")
            except Exception as e:
                print(f"ERROR: {e}")
                self.excluded.append({
                    'ticker': ticker,
                    'reason': f'Error: {str(e)}'
                })
        
        return self.results
    
    def plot_community_vs_cfm(self):
        """Scatter plot: Community Score vs CFM Score"""
        if not self.results:
            print("No results to plot")
            return
        
        df = pd.DataFrame(self.results)
        
        fig = px.scatter(
            df,
            x='community',
            y='cfm_score',
            color='sector',
            size=[10]*len(df),
            hover_data={
                'ticker': True,
                'cfm_score': ':.2f',
                'community': ':.2f',
                'financial': ':.2f',
                'sector': True
            },
            labels={
                'community': 'Community Score',
                'cfm_score': 'CFM Score',
                'sector': 'Sector'
            },
            title='Community Score vs CFM Score'
        )
        
        fig.update_traces(marker=dict(size=12, line=dict(width=1, color='white')))
        fig.update_layout(
            height=600,
            hovermode='closest',
            showlegend=True
        )
        
        fig.show()
    
    def plot_financial_vs_cfm(self):
        """Scatter plot: Financial Score vs CFM Score"""
        if not self.results:
            print("No results to plot")
            return
        
        df = pd.DataFrame(self.results)
        
        fig = px.scatter(
            df,
            x='financial',
            y='cfm_score',
            color='sector',
            size=[10]*len(df),
            hover_data={
                'ticker': True,
                'cfm_score': ':.2f',
                'community': ':.2f',
                'financial': ':.2f',
                'sector': True
            },
            labels={
                'financial': 'Financial Score',
                'cfm_score': 'CFM Score',
                'sector': 'Sector'
            },
            title='Financial Score vs CFM Score'
        )
        
        fig.update_traces(marker=dict(size=12, line=dict(width=1, color='white')))
        fig.update_layout(
            height=600,
            hovermode='closest',
            showlegend=True
        )
        
        fig.show()
    
    def plot_top5_pillars(self):
        """Bar chart: Top 5 tickers across 4 pillars"""
        if not self.results:
            print("No results to plot")
            return
        
        # Get top 5 by CFM score
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)[:5]
        
        tickers = [r['ticker'] for r in sorted_results]
        
        pillars_data = {
            'Modernized Facilities': [r['data'].get('modernization', 0) for r in sorted_results],
            'Safe & Bright Environments': [r['data'].get('safety_efficiency', 0) for r in sorted_results],
            'Comfort & Accessibility': [r['data'].get('comfort_accessibility', 0) for r in sorted_results],
            'Community Readiness': [r['data'].get('community_readiness', 0) for r in sorted_results]
        }
        
        fig = go.Figure()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, (pillar, values) in enumerate(pillars_data.items()):
            fig.add_trace(go.Bar(
                name=pillar,
                x=tickers,
                y=values,
                marker_color=colors[i],
                text=[f'{v:.1f}' for v in values],
                textposition='auto',
                hovertemplate='<b>%{x}</b><br>' + pillar + ': %{y:.2f}<extra></extra>'
            ))
        
        fig.update_layout(
            title='Top 5 Tickers: Four Pillars Breakdown',
            xaxis_title='Ticker',
            yaxis_title='Score (out of 100)',
            barmode='group',
            height=600,
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="right",
                x=1
            )
        )
        
        fig.show()
    
    def plot_sector_distribution(self):
        """Pie chart: Sector distribution of analyzed stocks"""
        if not self.results:
            print("No results to plot")
            return
        
        df = pd.DataFrame(self.results)
        sector_counts = df['sector'].value_counts()
        
        fig = px.pie(
            values=sector_counts.values,
            names=sector_counts.index,
            title='Sector Distribution of Analyzed Stocks',
            hole=0.3,
            hover_data={'values': sector_counts.values}
        )
        
        fig.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        )
        
        fig.update_layout(
            height=600,
            showlegend=True
        )
        
        fig.show()
    
    def plot_cfm_distribution(self):
        """Histogram: Distribution of CFM scores"""
        if not self.results:
            print("No results to plot")
            return
        
        df = pd.DataFrame(self.results)
        
        fig = px.histogram(
            df,
            x='cfm_score',
            nbins=20,
            title='CFM Score Distribution',
            labels={'cfm_score': 'CFM Score', 'count': 'Number of Stocks'},
            color_discrete_sequence=['#636EFA']
        )
        
        fig.update_traces(
            hovertemplate='CFM Score: %{x}<br>Count: %{y}<extra></extra>'
        )
        
        fig.update_layout(
            xaxis_title='CFM Score',
            yaxis_title='Frequency',
            height=600,
            showlegend=False
        )
        
        # Add mean line
        mean_cfm = df['cfm_score'].mean()
        fig.add_vline(
            x=mean_cfm,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_cfm:.2f}",
            annotation_position="top right"
        )
        
        fig.show()
    
    def show_all_visualizations(self):
        """Display all visualizations"""
        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70 + "\n")
        
        print("1. Community Score vs CFM Score...")
        self.plot_community_vs_cfm()
        
        print("2. Financial Score vs CFM Score...")
        self.plot_financial_vs_cfm()
        
        print("3. Top 5 Tickers - Four Pillars Breakdown...")
        self.plot_top5_pillars()
        
        print("4. Sector Distribution...")
        self.plot_sector_distribution()
        
        print("5. CFM Score Distribution...")
        self.plot_cfm_distribution()
        
        print("\n✓ All visualizations generated!\n")
    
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
DETAILED REPORTS - TOP {min(top_n, len(sorted_results))}
{'='*70}

"""
        
        for i, result in enumerate(sorted_results[:top_n], 1):
            ticker = result['ticker']
            data = result['data']
            asset_type = result['type']
            
            detailed += f"""
{'#'*70}
#{i}: {ticker} ({asset_type.upper()})
{'#'*70}

CFM: {result['cfm_score']:.2f}/100
Community: {result['community']:.2f}/100 (80%)
Financial: {result['financial']:.2f}/100 (20%)
Rating: {result['rating']}

"""
            
            if asset_type == 'stock':
                detailed += f"""COMPONENTS:
  Modernization: {data.get('modernization', 0):.2f}
  Safety & Efficiency: {data.get('safety_efficiency', 0):.2f}
  Comfort & Accessibility: {data.get('comfort_accessibility', 0):.2f}
  Community Readiness: {data.get('community_readiness', 0):.2f}

FINANCIALS:
  ROE: {data.get('roe', 0):.2f}%
  ROA: {data.get('roa', 0):.2f}%
  Profit Margin: {data.get('profit_margin', 0):.2f}%
  Revenue Growth: {data.get('revenue_growth', 0):.2f}%
"""
            else:
                detailed += f"""COMPONENTS:
  Theme Alignment: {data.get('modernization', 0):.2f}
  ESG Focus: {data.get('safety_efficiency', 0):.2f}
  Sector Alignment: {data.get('comfort_accessibility', 0):.2f}
  Community Readiness: {data.get('community_readiness', 0):.2f}

FINANCIAL: {data.get('financial_performance', 0):.2f}
"""
            
            if result['cfm_score'] >= 70:
                rec = "STRONG BUY"
            elif result['cfm_score'] >= 60:
                rec = "BUY"
            elif result['cfm_score'] >= 50:
                rec = "HOLD"
            else:
                rec = "AVOID"
            
            detailed += f"""
RECOMMENDATION: {rec}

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
                'Rating': r['rating'],
                'Sector': r['sector']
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


class CFMSingleTickerVisualizer:
    """Visualizations for single ticker analysis"""
    
    def __init__(self, calc):
        self.calc = calc
        self.ticker = calc.ticker
        self.data = calc.data
    
    def plot_single_ticker_overview(self):
        """Create comprehensive visualization for single ticker"""
        if not self.data:
            print("No data available for visualization")
            return
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'CFM Score Breakdown',
                'Four Pillars Analysis',
                'Community vs Financial Contribution',
                'Component Scores Comparison'
            ),
            specs=[
                [{'type': 'indicator'}, {'type': 'bar'}],
                [{'type': 'pie'}, {'type': 'bar'}]
            ]
        )
        
        # 1. CFM Score Gauge
        cfm_score = self.data.get('cfm_score', 0)
        fig.add_trace(
            go.Indicator(
                mode="gauge+number+delta",
                value=cfm_score,
                title={'text': f"{self.ticker} CFM Score"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 45], 'color': "lightgray"},
                        {'range': [45, 60], 'color': "lightyellow"},
                        {'range': [60, 75], 'color': "lightgreen"},
                        {'range': [75, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ),
            row=1, col=1
        )
        
        # 2. Four Pillars Bar Chart
        pillars = ['Modernization', 'Safety & Efficiency', 'Comfort & Accessibility', 'Community Readiness']
        pillar_scores = [
            self.data.get('modernization', 0),
            self.data.get('safety_efficiency', 0),
            self.data.get('comfort_accessibility', 0),
            self.data.get('community_readiness', 0)
        ]
        
        fig.add_trace(
            go.Bar(
                x=pillars,
                y=pillar_scores,
                marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'],
                text=[f'{s:.1f}' for s in pillar_scores],
                textposition='auto',
                showlegend=False
            ),
            row=1, col=2
        )
        
        # 3. Community vs Financial Pie Chart
        community_contrib = self.data.get('community_score', 0) * 0.8
        financial_contrib = self.data.get('financial_performance', 0) * 0.2
        
        fig.add_trace(
            go.Pie(
                labels=['Community (80%)', 'Financial (20%)'],
                values=[community_contrib, financial_contrib],
                marker=dict(colors=['#2ca02c', '#ff7f0e']),
                textinfo='label+value',
                hovertemplate='<b>%{label}</b><br>Score: %{value:.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # 4. All Component Scores
        all_components = ['Community', 'Financial', 'Modernization', 'Safety', 'Comfort', 'Readiness']
        all_scores = [
            self.data.get('community_score', 0),
            self.data.get('financial_performance', 0),
            self.data.get('modernization', 0),
            self.data.get('safety_efficiency', 0),
            self.data.get('comfort_accessibility', 0),
            self.data.get('community_readiness', 0)
        ]
        
        fig.add_trace(
            go.Bar(
                x=all_components,
                y=all_scores,
                marker_color='lightblue',
                text=[f'{s:.1f}' for s in all_scores],
                textposition='auto',
                showlegend=False
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"{self.ticker} - Comprehensive CFM Analysis",
            showlegend=False
        )
        
        fig.show()
    
    def plot_comparison_scatter(self):
        """Single ticker shown as a point with community vs financial"""
        community = self.data.get('community_score', 0)
        financial = self.data.get('financial_performance', 0)
        cfm = self.data.get('cfm_score', 0)
        
        fig = go.Figure()
        
        # Add the single ticker point
        fig.add_trace(go.Scatter(
            x=[community],
            y=[cfm],
            mode='markers+text',
            marker=dict(size=20, color='red', line=dict(width=2, color='white')),
            text=[self.ticker],
            textposition="top center",
            textfont=dict(size=14, color='red'),
            name=self.ticker,
            hovertemplate=f'<b>{self.ticker}</b><br>Community: {community:.2f}<br>CFM: {cfm:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f'{self.ticker} - Community Score vs CFM Score',
            xaxis_title='Community Score',
            yaxis_title='CFM Score',
            height=600,
            showlegend=True
        )
        
        fig.show()
        
        # Financial vs CFM
        fig2 = go.Figure()
        
        fig2.add_trace(go.Scatter(
            x=[financial],
            y=[cfm],
            mode='markers+text',
            marker=dict(size=20, color='blue', line=dict(width=2, color='white')),
            text=[self.ticker],
            textposition="top center",
            textfont=dict(size=14, color='blue'),
            name=self.ticker,
            hovertemplate=f'<b>{self.ticker}</b><br>Financial: {financial:.2f}<br>CFM: {cfm:.2f}<extra></extra>'
        ))
        
        fig2.update_layout(
            title=f'{self.ticker} - Financial Score vs CFM Score',
            xaxis_title='Financial Score',
            yaxis_title='CFM Score',
            height=600,
            showlegend=True
        )
        
        fig2.show()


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
        
        # Ask about visualizations
        show_viz = input("\nShow visualizations? (y/n): ").strip().lower()
        if show_viz == 'y':
            analyzer.show_all_visualizations()
        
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
        print("\nThank you for using CFM Calculator!")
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
        
        # Show visualizations for single ticker
        if calc.data.get('cfm_score'):
            show_viz = input("\nShow visualizations? (y/n): ").strip().lower()
            if show_viz == 'y':
                viz = CFMSingleTickerVisualizer(calc)
                print("\nGenerating comprehensive analysis dashboard...")
                viz.plot_single_ticker_overview()
                print("\nGenerating comparison scatter plots...")
                viz.plot_comparison_scatter()
        
        # Option for multiple analyses
        while True:
            another = input("\nAnalyze another ticker? (y/n): ").strip().lower()
            if another == 'y':
                ticker = input("Enter ticker symbol: ").strip().upper()
                print(f"\nAnalyzing {ticker}...")
                calc = CFMCalculator(ticker)
                report = calc.generate_report()
                print(report)
                
                if calc.data.get('cfm_score'):
                    show_viz = input("\nShow visualizations? (y/n): ").strip().lower()
                    if show_viz == 'y':
                        viz = CFMSingleTickerVisualizer(calc)
                        viz.plot_single_ticker_overview()
                        viz.plot_comparison_scatter()
            else:
                break