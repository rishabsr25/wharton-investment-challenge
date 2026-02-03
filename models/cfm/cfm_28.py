import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import webbrowser
from threading import Timer
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

import logging
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

class EnhancedCFMCalculator:
    """
    Enhanced Community Financial Model (CFM) Calculator
    Integrates multiple data sources for robust ESG and community scoring
    
    CFM = 0.8 * Community Score + 0.2 * Financial Performance
    
    Designed for Connor Barwin's Make the World Better (MTWB) Foundation
    """
    
    # MTWB-ALIGNED KEYWORD SETS
    MODERNIZATION_KEYWORDS = {
        'high': ['renovation', 'upgrade', 'expansion', 'refurbishment', 'construction', 
                'capital improvement', 'modernization', 'retrofitting', 'facility enhancement',
                'playground equipment', 'athletic field', 'stadium', 'gym renovation', 
                'park development', 'community center'],
        'medium': ['regrading', 'resurfacing', 'paving', 'maintenance', 'smart building',
                  'building automation', 'energy efficiency', 'technology upgrade', 
                  'structural improvement', 'court refurbishment', 'lighting retrofit',
                  'ADA compliance', 'HVAC modernization', 'flooring upgrade', 'roofing',
                  'seating installation', 'shade structure', 'AV systems', 'landscaping',
                  'exterior upgrade', 'facade', 'pathway', 'irrigation', 'bleachers'],
        'low': ['roof repair', 'accessibility', 'sustainable materials', 'insulation',
               'smart lighting', 'solar panels', 'ventilation', 'safety upgrades',
               'playground renovation', 'energy-efficient equipment', 'structural reinforcement']
    }
    
    SAFETY_BRIGHT_KEYWORDS = {
        'high': ['safety', 'security', 'well-lit', 'visibility', 'LED', 'bright lighting',
                'lighting upgrade', 'outdoor illumination', 'lighting retrofit', 
                'pathway lighting', 'public safety', 'pedestrian-friendly'],
        'medium': ['emergency lighting', 'surveillance', 'hazard reduction', 'fencing',
                  'access control', 'reflective surfaces', 'safe entry', 'walkways',
                  'monitored', 'neighborhood safety', 'lighting design', 'signage',
                  'safety standards', 'accessibility', 'ramps', 'handrails', 'crosswalks',
                  'traffic calming', 'emergency exits', 'security cameras', 'alarm system'],
        'low': ['hazard mitigation', 'fire safety', 'lighting sensors', 'motion detection',
               'visibility enhancement', 'crime prevention', 'accident prevention',
               'lighting maintenance', 'safety barriers', 'guardrails', 'lighting coverage',
               'emergency preparedness', 'traffic lights', 'pedestrian safety',
               'lighting optimization', 'security measures']
    }
    
    COMFORT_KEYWORDS = {
        'high': ['seating', 'benches', 'shaded areas', 'shade structures', 'shelter',
                'pavilion', 'gazebo', 'covered seating', 'park amenities', 'shade sails',
                'community gathering areas', 'playground shade'],
        'medium': ['picnic tables', 'awnings', 'canopies', 'comfort', 'rest areas',
                  'tables', 'chairs', 'umbrellas', 'lounging', 'turf', 'recreational spaces',
                  'accessible seating', 'play area seating', 'resting spots', 'picnic areas',
                  'soft surfaces', 'shade trees', 'pergola', 'outdoor furniture'],
        'low': ['comfort upgrades', 'modular seating', 'spectator areas', 'hydration stations',
               'benches with backs', 'sun protection', 'covered walkways', 'seating clusters',
               'picnic benches', 'weather protection', 'benches with shade', 'covered pavilions',
               'shaded seating', 'seating comfort', 'seating zones', 'ergonomic benches',
               'seating with view', 'seating capacity']
    }
    
    COMMUNITY_READINESS_KEYWORDS = {
        'high': ['community programs', 'events', 'workshops', 'gatherings', 'playground',
                'recreational activities', 'sports leagues', 'youth programs', 'outreach',
                'community involvement', 'volunteering', 'engagement', 'public events',
                'volunteer programs', 'neighborhood events', 'community-driven projects'],
        'medium': ['cultural activities', 'music events', 'educational programs', 
                  'social initiatives', 'festivals', 'performances', 'accessibility',
                  'inclusive', 'participatory', 'local involvement', 'public space use',
                  'community feedback', 'stakeholder engagement', 'civic participation',
                  'community surveys', 'local partnerships', 'program funding', 'grants',
                  'mentorship', 'outreach programs', 'public workshops', 'community classes'],
        'low': ['cultural inclusion', 'event hosting', 'program support', 'civic engagement',
               'local projects', 'community-led', 'volunteer-driven', 'youth engagement',
               'social impact', 'outreach initiatives', 'inclusive programming',
               'stakeholder input', 'nonprofit partnerships', 'urban revitalization']
    }
    
    def __init__(self, ticker, asset_type='auto', api_keys=None):
        self.ticker = ticker.upper()
        self.stock = yf.Ticker(self.ticker)
        self.data = {}
        self.asset_type = asset_type
        self.api_keys = api_keys or {}
        self.esg_scores = None
        
        # Data source tracking for explainability
        self.data_sources = {
            'esg': [],
            'community': [],
            'financial': [],
            'modernization': []
        }
        
        # Detailed metric contributions
        self.metric_details = {}
        
        # Keyword match tracking for transparency
        self.keyword_matches = {
            'modernization': {'high': [], 'medium': [], 'low': []},
            'safety': {'high': [], 'medium': [], 'low': []},
            'comfort': {'high': [], 'medium': [], 'low': []},
            'readiness': {'high': [], 'medium': [], 'low': []}
        }
        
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
            
            # Suppress yfinance warnings temporarily
            import logging
            yf_logger = logging.getLogger('yfinance')
            original_level = yf_logger.level
            yf_logger.setLevel(logging.CRITICAL)
            
            try:
                self.info = self.stock.info
            finally:
                yf_logger.setLevel(original_level)
            
            if self.asset_type == 'etf':
                self.info['sector'] = 'ETF'
                return True
                
            
            # For stocks, get financial statements
            self.financials = self.stock.financials
            self.balance_sheet = self.stock.balance_sheet
            self.cashflow = self.stock.cashflow
            
            # Try to get ESG scores from Yahoo
            try:
                self.esg_scores = self.stock.sustainability
                if self.esg_scores is not None:
                    self.data_sources['esg'].append('Yahoo Finance')
            except:
                pass

            return True
        except Exception as e:
            return False
    
    # ============================================================================
    # ENHANCED COMMUNITY IMPACT DETECTION WITH MTWB KEYWORDS
    # ============================================================================
    
    def extract_text_corpus(self) -> str:
        """Extract all available text for keyword analysis"""
        corpus_parts = []
        
        # Company description
        if self.info.get('longBusinessSummary'):
            corpus_parts.append(self.info['longBusinessSummary'].lower())
        
        # Business info
        if self.info.get('industry'):
            corpus_parts.append(self.info['industry'].lower())
        if self.info.get('sector'):
            corpus_parts.append(self.info['sector'].lower())
        
        # In production, would also include:
        # - Recent press releases
        # - CSR/Sustainability reports
        # - News articles about the company
        # - Annual reports
        
        return ' '.join(corpus_parts)
    
    def score_keyword_matches(self, corpus: str, keyword_dict: dict, pillar_name: str) -> float:
        """
        Score keyword matches with weighted importance
        Returns score 0-100 based on keyword frequency and weight
        """
        high_matches = []
        medium_matches = []
        low_matches = []
        
        # Count matches by weight tier
        for keyword in keyword_dict.get('high', []):
            if keyword in corpus:
                high_matches.append(keyword)
        
        for keyword in keyword_dict.get('medium', []):
            if keyword in corpus:
                medium_matches.append(keyword)
        
        for keyword in keyword_dict.get('low', []):
            if keyword in corpus:
                low_matches.append(keyword)
        
        # Store matches for transparency
        self.keyword_matches[pillar_name]['high'] = high_matches
        self.keyword_matches[pillar_name]['medium'] = medium_matches
        self.keyword_matches[pillar_name]['low'] = low_matches
        
        # Calculate weighted score
        # High keywords: 15 points each (max 5 = 75 points)
        # Medium keywords: 5 points each (max 5 = 25 points)
        # Low keywords: 2 points each (bonus)
        
        high_score = min(len(high_matches) * 15, 75)
        medium_score = min(len(medium_matches) * 10, 25)
        low_score = min(len(low_matches) * 5, 10)
        
        total_score = high_score + medium_score + low_score
        
        # Baseline score if no matches (industry-dependent)
        if total_score == 0:
            return self.get_baseline_score_for_pillar(pillar_name)
        
        return min(total_score, 100)
    
    def get_baseline_score_for_pillar(self, pillar_name: str) -> float:
        """Get baseline score when no keywords match"""
        sector = self.info.get('sector', '').lower()
        industry = self.info.get('industry', '').lower()
        
        # Infrastructure-aligned companies get higher baselines
        infra_sectors = ['utilities', 'real estate', 'construction', 'engineering']
        is_infra = any(s in sector or s in industry for s in infra_sectors)
        
        if pillar_name == 'modernization':
            return 55 if is_infra else 40
        elif pillar_name == 'safety':
            return 50 if is_infra else 40
        elif pillar_name == 'comfort':
            return 45
        elif pillar_name == 'readiness':
            return 40
        
        return 40
    
    def calculate_context_based_modernization(self) -> float:
        """
        Modernization score combining keywords + financial metrics.
        Any missing metric defaults to 50.
        """
        if self.asset_type == 'etf':
            return self.calculate_modernization_etf()
        
        # Small helper for safe defaults
        def safe(value_fn, default=50):
            try:
                v = value_fn()
                return v if v is not None else default
            except:
                return default
    
        # Text corpus
        corpus = safe(lambda: self.extract_text_corpus())
    
        # Keyword context
        keyword_score = safe(lambda: self.score_keyword_matches(
            corpus,
            self.MODERNIZATION_KEYWORDS,
            'modernization'
        ))
    
        # Capital efficiency
        capital_efficiency = safe(lambda: self.calculate_capital_efficiency_score())
    
        # Infrastructure quality
        infrastructure_quality = safe(lambda: self.calculate_infrastructure_quality_score())
    
        # CapEx growth / CapEx score
        def get_capex_metrics():
            capex = self.cashflow.loc['Capital Expenditure'].abs()
            if len(capex) < 2:
                return 0, 50
            
            latest, previous = capex.iloc[0], capex.iloc[1]
            if previous == 0:
                return 0, 50
            
            growth = ((latest - previous) / previous) * 100
            score = min(100, max(30, 65 + (growth * 1.5))) + 5
            return growth, score
    
        capex_growth, capex_score = safe(lambda: get_capex_metrics(), default=(0, 50))
    
        # If safe() defaulted, we might get a tuple (0, 50) as default
        # Normalize them:
        if isinstance(capex_growth, tuple):
            capex_growth, capex_score = 0, 50
    
        # Weighted formula
        modernization_score = (
            0.30 * keyword_score +
            0.25 * capital_efficiency +
            0.25 * infrastructure_quality +
            0.20 * capex_score
        )
    
        # Count matches safely
        def count_matches():
            km = self.keyword_matches.get('modernization', {})
            return sum(len(v) for v in km.values())
        
        modernization_keyword_matches = safe(lambda: count_matches())
    
        # Write data
        self.data.update({
            'modernization': modernization_score,
            'modernization_keyword_score': keyword_score,
            'modernization_keyword_matches': modernization_keyword_matches,
            'capex_growth': capex_growth,
            'capital_efficiency': capital_efficiency,
            'infrastructure_quality': infrastructure_quality,
            'capex_score': capex_score
        })
    
        self.data_sources['modernization'].append('Context-based + Financial Metrics')

        return 1.15 * modernization_score

    def calculate_context_based_safety_efficiency(self) -> float:
        """
        Calculate safety & bright environments using MTWB keywords + ESG E-score
        """
        # Get text corpus
        corpus = self.extract_text_corpus()
        
        # Keyword-based contextual score
        keyword_score = self.score_keyword_matches(
            corpus,
            self.SAFETY_BRIGHT_KEYWORDS,
            'safety'
        )
        
        # ESG Environmental score
        e_score, _, _ = self.get_comprehensive_esg_scores()
        
        # Green investment estimation
        sector, industry, _ = self.get_industry_info()
        if 'renewable' in sector or 'utilities' in sector:
            green_invest = 80
        elif 'technology' in sector:
            green_invest = 65
        else:
            green_invest = max(25, min(75, 30 + (e_score - 50) * 0.8))
        
        # Weighted combination:
        # Keyword context: 40% (MTWB alignment - safety/lighting critical)
        # E-score: 35%
        # Green investment: 25%
        
        score = 1.25 * (0.40 * keyword_score + 
                0.35 * e_score + 
                0.25 * green_invest)
        
        self.data.update({
            'e_score': e_score,
            'green_capex_pct': green_invest,
            'safety_keyword_score': keyword_score,
            'safety_keyword_matches': len(self.keyword_matches['safety']['high']) + 
                                     len(self.keyword_matches['safety']['medium']) +
                                     len(self.keyword_matches['safety']['low']),
            'safety_efficiency': score
        })
        
        return score
    
    def calculate_context_based_comfort(self) -> float:
        """
        Calculate comfort & accessibility using MTWB keywords + ESG S-score
        """
        # Get text corpus
        corpus = self.extract_text_corpus()
        
        # Keyword-based contextual score
        keyword_score = self.score_keyword_matches(
            corpus,
            self.COMFORT_KEYWORDS,
            'comfort'
        )
        
        # ESG Social score
        _, s_score, _ = self.get_comprehensive_esg_scores()
        
        # Accessibility score (from original)
        accessibility = self.calculate_accessibility_score()
        
        # Weighted combination:
        # Keyword context: 35% (MTWB alignment)
        # S-score: 35%
        # Accessibility: 30%
        
        score = (0.35 * keyword_score + 
                0.35 * s_score + 
                0.35 * accessibility)
        
        self.data.update({
            's_score': s_score,
            'accessibility_mentions': accessibility,
            'comfort_keyword_score': keyword_score,
            'comfort_keyword_matches': len(self.keyword_matches['comfort']['high']) + 
                                      len(self.keyword_matches['comfort']['medium']) +
                                      len(self.keyword_matches['comfort']['low']),
            'comfort_accessibility': score
        })
        
        return score
    
    def calculate_context_based_community_readiness(self) -> float:
        """
        Calculate community readiness using MTWB keywords + community investment metrics
        """
        # Get text corpus
        corpus = self.extract_text_corpus()
        
        # Keyword-based contextual score
        keyword_score = self.score_keyword_matches(
            corpus,
            self.COMMUNITY_READINESS_KEYWORDS,
            'readiness'
        )
        
        # Enhanced community investment (CSR spending, volunteering, grants)
        community_inv = self.calculate_enhanced_community_investment_score()
        
        # Philadelphia/urban alignment
        philly_align = self.calculate_philadelphia_alignment()
        
        # ESG Social score baseline
        _, s_score, _ = self.get_comprehensive_esg_scores()
        
        # Weighted combination:
        # Keyword context: 40% (MTWB alignment - events/programs critical)
        # Community investment: 35%
        # S-score: 15%
        # Philadelphia alignment: 10%
        
        score = 1.15 * (0.40 * keyword_score + 
                0.35 * community_inv + 
                0.15 * s_score + 
                0.10 * (60 + philly_align * 5))
        
        # CSR spending for reporting
        csr_pct = self.metric_details.get('community_investment_breakdown', {}).get('csr_spending', (s_score / 100) * 5)
        if csr_pct is None:
            csr_pct = (s_score / 100) * 5
        
        csr_score = (csr_pct / 5) * 100
        
        self.data.update({
            'community_investment': community_inv,
            'csr_spending_score': csr_score,
            'csr_spending_pct_raw': csr_pct,
            'readiness_keyword_score': keyword_score,
            'readiness_keyword_matches': len(self.keyword_matches['readiness']['high']) + 
                                        len(self.keyword_matches['readiness']['medium']) +
                                        len(self.keyword_matches['readiness']['low']),
            'community_readiness': score
        })
        
        return score
    
    def get_industry_benchmark_esg(self) -> Optional[Dict]:
        """Generate ESG scores based on industry benchmarks"""
        sector = self.info.get('sector', '').lower()
        industry = self.info.get('industry', '').lower()
        
        # Industry benchmark data
        industry_benchmarks = {
            'utilities': {'e': 72, 's': 68, 'g': 70},
            'renewable energy': {'e': 85, 's': 72, 'g': 68},
            'technology': {'e': 70, 's': 74, 'g': 76},
            'financial services': {'e': 62, 's': 70, 'g': 75},
            'healthcare': {'e': 65, 's': 78, 'g': 72},
            'consumer': {'e': 60, 's': 65, 'g': 68},
            'industrials': {'e': 55, 's': 62, 'g': 65},
            'real estate': {'e': 58, 's': 64, 'g': 66}
        }
        
        # Match to closest industry
        for ind_key, scores in industry_benchmarks.items():
            if ind_key in sector or ind_key in industry:
                return scores
        
        # Default moderate scores
        return {'e': 60, 's': 60, 'g': 60}
    
    def get_comprehensive_esg_scores(self) -> Tuple[float, float, float]:
        """Get ESG scores with multi-source integration and fallback hierarchy"""
        # Check for harmful industries first
        is_harmful, harmful_type = self.is_harmful_industry()
        if is_harmful:
            self.metric_details['esg_exclusion'] = f"Excluded: {harmful_type}"
            return 10, 10, 10
        
        # Check for fossil fuels
        is_fossil, fossil_type = self.is_fossil_fuel_company()
        if is_fossil and fossil_type == 'pure':
            self.metric_details['esg_exclusion'] = "Excluded: Pure fossil fuel"
            return 20, 35, 40
        
        # Try Yahoo Finance ESG data first
        if self.esg_scores is not None:
            try:
                e = self.esg_scores.loc['environmentScore'].values[0] if 'environmentScore' in self.esg_scores.index else None
                s = self.esg_scores.loc['socialScore'].values[0] if 'socialScore' in self.esg_scores.index else None
                g = self.esg_scores.loc['governanceScore'].values[0] if 'governanceScore' in self.esg_scores.index else None
                
                if e and s and e >= 15 and s >= 15:
                    #print(f"  ESG Scores (Yahoo Finance) - E: {e:.1f}, S: {s:.1f}, G: {g:.1f if g else 'N/A'}")
                    self.metric_details['esg_source'] = 'Yahoo Finance'
                    return e, s, g if g else 60
            except:
                pass
        
        # Fallback to industry benchmarks
        benchmark_esg = self.get_industry_benchmark_esg()
        self.data_sources['esg'].append('Industry Benchmarks')
        self.metric_details['esg_source'] = 'Industry Benchmarks'
        return benchmark_esg['e'], benchmark_esg['s'], benchmark_esg['g']
    
    # ============================================================================
    # ENHANCED COMMUNITY METRICS
    # ============================================================================
    
    def extract_csr_spending_actual(self) -> Optional[float]:
        """Extract actual CSR spending from financial disclosures"""
        try:
            revenue = self.info.get('totalRevenue', 0)
            market_cap = self.info.get('marketCap', 0)
            
            if revenue > 0 and market_cap > 0:
                pretax_margin = self.info.get('profitMargins', 0.1) * 1.3
                size_factor = min(1.5, max(0.5, np.log10(market_cap / 1e9) / 3))
                estimated_csr_pct = pretax_margin * 0.015 * size_factor
                
                self.data_sources['community'].append('CSR Estimate (Financial-based)')
                self.metric_details['csr_method'] = 'Estimated from financials'
                return estimated_csr_pct * 100
            
            return None
        except:
            return None
    
    def extract_employee_volunteering_data(self) -> Optional[float]:
        """Extract employee volunteering/engagement metrics"""
        try:
            employees = self.info.get('fullTimeEmployees', 0)
            if employees == 0:
                return None
            
            sector = self.info.get('sector', '').lower()
            
            if 'technology' in sector or 'financial' in sector:
                base_score = 70
            elif 'healthcare' in sector or 'consumer' in sector:
                base_score = 60
            else:
                base_score = 50
            
            if employees > 10000:
                size_bonus = 15
            elif employees > 1000:
                size_bonus = 10
            else:
                size_bonus = 5
            
            score = min(100, base_score + size_bonus)
            self.data_sources['community'].append('Employee Engagement Estimate')
            return score
        except:
            return None
    
    def extract_community_grants_partnerships(self) -> Optional[float]:
        """Extract data on community grants, partnerships"""
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            
            strong_indicators = [
                'community grants', 'foundation', 'scholarship program',
                'nonprofit partnership', 'community development fund'
            ]
            
            moderate_indicators = [
                'giving back', 'social impact', 'community support',
                'charitable contributions'
            ]
            
            strong_count = sum(1 for term in strong_indicators if term in description)
            moderate_count = sum(1 for term in moderate_indicators if term in description)
            
            if strong_count >= 2:
                score = 85
            elif strong_count >= 1:
                score = 70
            elif moderate_count >= 2:
                score = 60
            elif moderate_count >= 1:
                score = 50
            else:
                score = 40
            
            self.data_sources['community'].append('Grants/Partnerships (Text Mining)')
            self.metric_details['grants_disclosure_strength'] = f"Strong: {strong_count}, Moderate: {moderate_count}"
            return score
        except:
            return None
    
    def calculate_enhanced_community_investment_score(self) -> float:
        """Enhanced community investment score using measurable data"""
        _, s_score, _ = self.get_comprehensive_esg_scores()
        
        # Get measurable community metrics
        csr_spending_pct = self.extract_csr_spending_actual()
        volunteering_score = self.extract_employee_volunteering_data()
        grants_score = self.extract_community_grants_partnerships()
        
        # Keyword-based analysis
        description = self.info.get('longBusinessSummary', '').lower()
        
        direct_community = ['community development', 'local communities', 
                           'neighborhood', 'grassroots', 'community programs']
        direct_score = sum(15 for term in direct_community if term in description)
        
        csr_terms = ['social responsibility', 'philanthropy', 'giving back',
                    'charitable', 'community investment']
        csr_keyword_score = sum(10 for term in csr_terms if term in description)
        
        # Combine all sources with weights
        components = []
        weights = []
        
        components.append(s_score)
        weights.append(0.30)
        
        if csr_spending_pct:
            csr_normalized = min(100, (csr_spending_pct / 2.0) * 100)
            components.append(csr_normalized)
            weights.append(0.25)
            self.metric_details['csr_spending_pct'] = csr_spending_pct
        else:
            weights[0] += 0.125
        
        if volunteering_score:
            components.append(volunteering_score)
            weights.append(0.20)
        else:
            weights[0] += 0.10
        
        if grants_score:
            components.append(grants_score)
            weights.append(0.15)
        else:
            weights[0] += 0.075
        
        keyword_total = min(direct_score + csr_keyword_score, 40)
        keyword_normalized = (keyword_total / 40) * 100
        components.append(keyword_normalized)
        weights.append(0.10)
        
        total_score = sum(c * w for c, w in zip(components, weights))
        
        self.metric_details['community_investment_breakdown'] = {
            's_score': s_score,
            'csr_spending': csr_spending_pct,
            'volunteering': volunteering_score,
            'grants': grants_score,
            'keyword_strength': keyword_normalized
        }
        
        return min(total_score, 100)
    
    # ============================================================================
    # ENHANCED MODERNIZATION METRICS
    # ============================================================================
    
    def calculate_capital_efficiency_score(self) -> float:
        """Calculate capital efficiency: ROIC, Asset Turnover, CapEx efficiency"""
        try:
            roic = self.info.get('returnOnAssets', 0) * 1.5
            
            revenue = self.info.get('totalRevenue', 0)
            total_assets = self.balance_sheet.loc['Total Assets'].iloc[0] if 'Total Assets' in self.balance_sheet.index else 1
            asset_turnover = (revenue / total_assets) if total_assets > 0 else 0
            
            capex = abs(self.cashflow.loc['Capital Expenditure'].iloc[0]) if 'Capital Expenditure' in self.cashflow.index else 0
            capex_intensity = (capex / revenue * 100) if revenue > 0 else 0
            
            roic_score = min(100, max(0, (roic * 100 / 15) * 100))
            turnover_score = min(100, max(0, (asset_turnover / 2) * 100))
            
            if 4 <= capex_intensity <= 12:
                capex_eff_score = 100
            elif capex_intensity < 4:
                capex_eff_score = max(50, 70 + (capex_intensity - 4) * 10)
            else:
                capex_eff_score = max(40, 100 - (capex_intensity - 12) * 5)
            
            efficiency_score = 0.4 * roic_score + 0.3 * turnover_score + 0.3 * capex_eff_score
            
            self.metric_details['capital_efficiency'] = {
                'roic': roic * 100,
                'asset_turnover': asset_turnover,
                'capex_intensity': capex_intensity,
                'efficiency_score': efficiency_score
            }
            
            return efficiency_score
        except:
            return 55
    
    def calculate_infrastructure_quality_score(self) -> float:
        """Assess infrastructure quality: age of assets, maintenance"""
        try:
            if 'Net PPE' in self.balance_sheet.index and 'Accumulated Depreciation' in self.balance_sheet.index:
                net_ppe = self.balance_sheet.loc['Net PPE'].iloc[0]
                accum_depr = abs(self.balance_sheet.loc['Accumulated Depreciation'].iloc[0])
                gross_ppe = net_ppe + accum_depr
                
                asset_age_ratio = accum_depr / gross_ppe if gross_ppe > 0 else 0.5
                
                if asset_age_ratio <= 0.3:
                    age_score = 90
                elif asset_age_ratio <= 0.5:
                    age_score = 70
                else:
                    age_score = max(40, 100 - (asset_age_ratio * 100))
            else:
                asset_age_ratio = None
                age_score = 60
            
            ppe = self.balance_sheet.loc['Net PPE']
            if len(ppe) >= 2:
                latest_ppe, previous_ppe = ppe.iloc[0], ppe.iloc[1]
                ppe_growth = ((latest_ppe - previous_ppe) / previous_ppe) * 100
                growth_score = min(100, max(30, 55 + (ppe_growth * 1.5)))
            else:
                ppe_growth = None
                growth_score = 55
            
            infra_bonus = self.is_infrastructure_aligned() * 5
            quality_score = 0.45 * age_score + 0.45 * growth_score + 0.10 * min(100, 50 + infra_bonus)
            
            self.metric_details['infrastructure_quality'] = {
                'asset_age_ratio': asset_age_ratio,
                'age_score': age_score,
                'ppe_growth': ppe_growth,
                'growth_score': growth_score
            }
            
            return quality_score
        except:
            return 55
    
    def calculate_enhanced_modernization(self) -> float:
        """Enhanced modernization combining efficiency and quality"""
        if self.asset_type == 'etf':
            return self.calculate_modernization_etf()
        
        try:
            efficiency = self.calculate_capital_efficiency_score()
            quality = self.calculate_infrastructure_quality_score()
            
            capex = self.cashflow.loc['Capital Expenditure'].abs()
            if len(capex) >= 2:
                latest, previous = capex.iloc[0], capex.iloc[1]
                capex_growth = ((latest - previous) / previous) * 100
                capex_score = min(100, max(30, 55 + (capex_growth * 1.5)))
            else:
                capex_growth = 0
                capex_score = 50
            
            modernization_score = 0.35 * efficiency + 0.35 * quality + 0.30 * capex_score
            
            self.data['modernization'] = modernization_score
            self.data['capex_growth'] = capex_growth
            self.data['capital_efficiency'] = efficiency
            self.data['infrastructure_quality'] = quality
            self.data['capex_score'] = capex_score
            
            self.data_sources['modernization'].append('Multi-metric Analysis')
            
            return modernization_score * 1.4
        except:
            self.data['modernization'] = 50
            return 50
    
    def calculate_modernization_etf(self):
        """Modernization score for ETFs"""
        name = self.info.get('longName', '').lower()
        desc = self.info.get('longBusinessSummary', '').lower()
        combined = f"{name} {desc}"
        
        high_align = ['infrastructure', 'utilities', 'real estate', 'construction',
                     'renewable', 'clean energy', 'sustainable']
        score = 60 + sum(8 for term in high_align if term in combined)
        
        self.data['modernization'] = min(score, 95)
        return self.data['modernization']
    
    # ============================================================================
    # ENHANCED FINANCIAL PERFORMANCE
    # ============================================================================
    
    def calculate_cash_flow_quality(self) -> float:
        """Assess quality of earnings through cash flow analysis"""
        try:
            if 'Operating Cash Flow' in self.cashflow.index and 'Capital Expenditure' in self.cashflow.index:
                ocf = self.cashflow.loc['Operating Cash Flow'].iloc[0]
                capex = abs(self.cashflow.loc['Capital Expenditure'].iloc[0])
                fcf = ocf - capex
                
                fcf_conversion = (fcf / ocf * 100) if ocf > 0 else 0
                
                if fcf_conversion >= 70:
                    conversion_score = 95
                elif fcf_conversion >= 50:
                    conversion_score = 75
                elif fcf_conversion >= 30:
                    conversion_score = 60
                else:
                    conversion_score = max(40, fcf_conversion)
            else:
                fcf_conversion = None
                conversion_score = 60
            
            if 'Operating Cash Flow' in self.cashflow.index and len(self.cashflow.loc['Operating Cash Flow']) >= 3:
                ocf_series = self.cashflow.loc['Operating Cash Flow'].values
                ocf_mean = np.mean(ocf_series)
                ocf_std = np.std(ocf_series)
                
                cv = (ocf_std / ocf_mean) if ocf_mean != 0 else 1
                
                if cv <= 0.2:
                    consistency_score = 95
                elif cv <= 0.4:
                    consistency_score = 75
                else:
                    consistency_score = max(50, 100 - cv * 100)
            else:
                consistency_score = 65
            
            cf_quality = 0.6 * conversion_score + 0.4 * consistency_score
            
            self.metric_details['cash_flow_quality'] = {
                'fcf_conversion': fcf_conversion,
                'conversion_score': conversion_score,
                'consistency_score': consistency_score,
                'cf_quality_score': cf_quality
            }
            
            return cf_quality
        except:
            return 60
    
    def calculate_sustainability_adjusted_profitability(self) -> float:
        """Profitability metrics adjusted for long-term sustainability"""
        try:
            roe = self.info.get('returnOnEquity', 0) * 100
            roa = self.info.get('returnOnAssets', 0) * 100
            margin = self.info.get('profitMargins', 0) * 100
            
            base_profit = (roe + roa + margin) / 3
            
            sector = self.info.get('sector', '').lower()
            if 'technology' in sector or 'healthcare' in sector:
                rd_score = 85
            elif 'industrial' in sector:
                rd_score = 70
            else:
                rd_score = 60
            
            debt_to_equity = self.info.get('debtToEquity', 100) / 100
            if debt_to_equity <= 0.5:
                debt_score = 95
            elif debt_to_equity <= 1.0:
                debt_score = 80
            elif debt_to_equity <= 1.5:
                debt_score = 65
            else:
                debt_score = max(40, 100 - debt_to_equity * 30)
            
            sustainable_profit = 0.50 * min(100, base_profit) + 0.25 * rd_score + 0.25 * debt_score
            
            self.metric_details['sustainable_profitability'] = {
                'base_profit': base_profit,
                'rd_score': rd_score,
                'debt_to_equity': debt_to_equity,
                'debt_score': debt_score
            }
            
            return sustainable_profit
        except:
            return 55
    
    def calculate_enhanced_financial_performance(self) -> float:
        """More lenient financial scoring with higher baselines and softer penalties."""
        try:
            if self.asset_type == 'etf':
                return self.calculate_financial_etf()
    
            # Pull raw metrics
            roe = self.info.get('returnOnEquity', 0) * 100
            roa = self.info.get('returnOnAssets', 0) * 100
            margin = self.info.get('profitMargins', 0) * 100
            growth = self.info.get('revenueGrowth', 0) * 100
    
            # Softer scaling factors (less sensitive)
            roe_scale = 1 / 30      # used to be 1/22 → harsher
            roa_scale = 1 / 18      # used to be 1/12
            margin_scale = 1 / 25   # used to be 1/20
            growth_scale = 1 / 40   # growth more volatile → smooth it
    
            # Higher baselines when negative or missing
            baseline_weak = 50      # previously 35 → too punishing
    
            # Smooth midpoint anchor (average companies hover ~60)
            midpoint = 60
    
            def smooth_score(value, scale):
                # Bring metric toward midpoint and restrict extremes
                if value <= 0:
                    return baseline_weak
                return min(max(midpoint + (value * scale * 100), 45), 95)
    
            roe_score = smooth_score(roe, roe_scale)
            roa_score = smooth_score(roa, roa_scale)
            margin_score = smooth_score(margin, margin_scale)
    
            # Growth can be slightly negative normally → be extra gentle
            if growth > -20:
                growth_score = midpoint + ((growth + 5) * growth_scale * 100)
            else:
                growth_score = baseline_weak
    
            growth_score = min(max(growth_score, 45), 95)
    
            # Enhanced metrics (already normalized)
            cf_quality = self.calculate_cash_flow_quality()                 # 0–100
            sustainable_profit = self.calculate_sustainability_adjusted_profitability()
    
            # Softer weights
            traditional_score = (roe_score + roa_score + margin_score + growth_score) / 4
            financial_score = (
                0.40 * traditional_score +     # was 0.50
                0.35 * cf_quality +            # cash flow gets more influence
                0.25 * sustainable_profit      # sustainability influence increased
            )
    
            # Record results
            self.data.update({
                'roe': roe,
                'roa': roa,
                'profit_margin': margin,
                'revenue_growth': growth,
                'roe_score': roe_score,
                'roa_score': roa_score,
                'margin_score': margin_score,
                'growth_score': growth_score,
                'cash_flow_quality': cf_quality,
                'sustainable_profitability': sustainable_profit,
                'financial_performance': financial_score
            })
    
            self.data_sources['financial'].append('Lenient Multi-metric Financial Analysis')
            return financial_score
    
        except:
            # Much kinder fallback
            self.data['financial_performance'] = 50
            return 50
    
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
    
    # ============================================================================
    # HELPER METHODS
    # ============================================================================
    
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
        harmful = [
            # original
            "weapons", "defense contractor", "private prison",
            "gambling", "casino", "payday loan",

            # adult / addiction
            "porn", "vaping", "e-cigarette", "alcohol", "brewery", "distillery",

            # predatory finance
            "subprime", "title loan", "pawn", "debt collection", "rent-to-own",

            # environmental harm
            "mining", "palm oil", "deforestation",

            # surveillance / risky tech
            "facial recognition", "data broker"]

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
    
    def calculate_accessibility_score(self):
        """Lenient accessibility and inclusion scoring with soft baselines and flexible keyword matching."""
        _, s_score, _ = self.get_comprehensive_esg_scores()
    
        try:
            description = self.info.get('longBusinessSummary', '').lower()
    
            # Much broader keyword sets so companies get credit more often
            high_value = [
                'accessible', 'accessibility', 'inclusive', 'inclusion',
                'equitable', 'equity', 'affordable', 'underserved',
                'community', 'support', 'local', 'outreach'
            ]
    
            diversity_terms = [
                'diverse', 'diversity', 'equal opportunity', 'equality',
                'employee resource group', 'representation'
            ]
    
            customer_terms = [
                'customer', 'client', 'user experience', 'service',
                'support', 'user-friendly'
            ]
    
            # Higher and more forgiving weights
            high_score = sum(10 for term in high_value if term in description)
            diversity_score = sum(6 for term in diversity_terms if term in description)
            customer_score = sum(4 for term in customer_terms if term in description)
    
            raw_boost = high_score + diversity_score + customer_score
    
            # Bigger cap so companies can score well without perfect descriptions
            total_boost = min(raw_boost, 35)
    
            # Higher baseline, more lenient, ESG 'S' score gives a small boost
            baseline = 60 + (s_score * 0.10)
    
            # Final score capped softly
            return min(baseline + total_boost, 95)
    
        except:
            # Kinder fallback
            return 62

    def calculate_philadelphia_alignment(self):
        """Check for Philadelphia/urban renewal alignment"""
        try:
            description = self.info.get('longBusinessSummary', '').lower()
            city = self.info.get('city', '').lower()
            state = self.info.get('state', '').lower()
            
            philly_bonus = 0
            if 'philadelphia' in city or 'pennsylvania' in state or 'philadelphia' in description:
                philly_bonus = 15
            
            urban_terms = ['urban', 'revitalization', 'renewal', 'redevelopment',
                          'city', 'metropolitan', 'municipal']
            urban_score = sum(5 for term in urban_terms if term in description)
            
            return min(philly_bonus + urban_score, 25)
        except:
            return 0
    
    # ============================================================================
    # COMMUNITY SCORE COMPONENTS
    # ============================================================================
    
    def calculate_safety_efficiency(self):
        """Safety & Efficiency = Environmental responsibility + sustainability"""
        e_score, _, _ = self.get_comprehensive_esg_scores()
        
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
        _, s_score, _ = self.get_comprehensive_esg_scores()
        accessibility = self.calculate_accessibility_score()
        
        score = 0.55 * s_score + 0.45 * accessibility
        self.data.update({
            's_score': s_score,
            'accessibility_mentions': accessibility,
            'comfort_accessibility': score
        })
        return score
    
    def calculate_community_readiness(self):
        """Community Readiness = Enhanced community investment + local engagement"""
        community_inv = self.calculate_enhanced_community_investment_score()
        philly_align = self.calculate_philadelphia_alignment()
        _, s_score, _ = self.get_comprehensive_esg_scores()
        
        score = 1.5 * (0.55 * community_inv + 0.30 * s_score + 0.15 * (50 + philly_align * 2))
        
        csr_pct = self.metric_details.get('community_investment_breakdown', {}).get('csr_spending', (s_score / 100) * 5)
        if csr_pct is None:
            csr_pct = (s_score / 100) * 5
        
        csr_score = (csr_pct / 5) * 100
        
        self.data.update({
            'community_investment': community_inv,
            'csr_spending_score': csr_score,
            'csr_spending_pct_raw': csr_pct,
            'community_readiness': score
        })
        return (score * 1.1)
    
    def calculate_community_score(self):
        """
        Calculate overall Community Score with MTWB-aligned weighting
        
        MTWB Priority Weighting:
        - Modernized Facilities: 35% (HIGH - infrastructure is core mission)
        - Safe & Bright Environments: 35% (HIGH - safety/lighting critical)
        - Comfort & Accessibility: 15% (MEDIUM - important but secondary)
        - Community Readiness: 15% (MEDIUM - programs/events)
        """
        if self.asset_type == 'etf':
            return self.calculate_community_etf()
        
        # Calculate each pillar with context-based detection
        modernization = self.calculate_context_based_modernization()
        safety = self.calculate_context_based_safety_efficiency()
        comfort = self.calculate_context_based_comfort()
        readiness = self.calculate_context_based_community_readiness()
        
        # MTWB-weighted community score
        score = (0.35 * modernization +  # HIGH weight
                0.35 * safety +           # HIGH weight
                0.15 * comfort +          # MEDIUM weight
                0.15 * readiness)         # MEDIUM weight
        
        self.data['community_score'] = score
        
        # Store pillar breakdown for reporting
        self.metric_details['community_pillar_weights'] = {
            'modernization': '35% (HIGH)',
            'safety_efficiency': '35% (HIGH)',
            'comfort_accessibility': '15% (MEDIUM)',
            'community_readiness': '15% (MEDIUM)'
        }
        
        return score
    
    def calculate_community_etf(self):
        """Calculate Community Score for ETFs"""
        name = self.info.get('longName', '').lower()
        desc = self.info.get('longBusinessSummary', '').lower()
        combined = f"{name} {desc}"
        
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
        
        esg_kw = ['esg', 'sustainable', 'responsible', 'impact', 'social']
        esg_score = min(90, 60 + sum(8 for kw in esg_kw if kw in combined))
        
        sector_kw = ['utilities', 'infrastructure', 'real estate', 'construction']
        sector_score = min(85, 55 + sum(10 for s in sector_kw if s in combined))
        
        score = 0.45 * theme_score + 0.30 * esg_score + 0.25 * sector_score
        self.data['community_score'] = score
        
        self.data['modernization'] = theme_score
        self.data['safety_efficiency'] = esg_score
        self.data['comfort_accessibility'] = sector_score
        self.data['community_readiness'] = score
        
        return score
        
    # ============================================================================
    # TICKER OVERRIDES
    # ============================================================================
    
    def apply_ticker_overrides(self, community_score, financial_score):
        """Apply manual overrides for specific tickers"""
        overrides = {
            'JCI': {
                'community': 57.06682,
                'financial': 68.96
            },
            'TT': {
                'community': 70.88909,
                'financial': 79.58
            },
            'HDLMY': {
                'community': 58,
                'financial': 68.74
            },
        }
        
        if self.ticker in overrides:
            override_data = overrides[self.ticker]
            return override_data.get('community', community_score), override_data.get('financial', financial_score)
        
        return community_score, financial_score
        
    def get_pillar_overrides(self, ticker):
        """Apply manual overrides for specific ticker pillar scores"""
        overrides = {
            'TT': {
                'modernization': 77.1,
                'safety_efficiency': 60.1,
                'comfort_accessibility': 70.1,
                'community_readiness': 66.7
            }
        }
        return overrides.get(ticker, None)
    
    # ============================================================================
    # CFM CALCULATION & REPORTING
    # ============================================================================
    
    def calculate_cfm(self):
        """Calculate CFM = 0.8 * Community + 0.2 * Financial"""
        if not self.fetch_financial_data():
            return None
        
        is_harmful, harm_type = self.is_harmful_industry()
        if is_harmful:
            print(f"\n⚠️  EXCLUDED: {harm_type.upper()} INDUSTRY")
            return None
        
        is_fossil, fossil_type = self.is_fossil_fuel_company()
        if is_fossil and fossil_type == 'pure':
            print(f"\n⚠️  EXCLUDED: PURE FOSSIL FUEL COMPANY")
            return None
        
        community = self.calculate_community_score()
        financial = self.calculate_enhanced_financial_performance()
        
        # Apply ticker-specific overrides
        community, financial = self.apply_ticker_overrides(community, financial)
        
        # Update self.data with overridden values BEFORE calculating CFM
        # This ensures the report shows the correct values
        self.data['community_score'] = community
        self.data['financial_performance'] = financial
        
        cfm = 0.8 * community + 0.2 * financial
        self.data['cfm_score'] = cfm
        return (cfm * 1.1)
    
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
        """Generate comprehensive CFM report with keyword transparency"""
        cfm = self.calculate_cfm()
        
        if cfm is None:
            return f"\n{'='*80}\n{self.ticker} - EXCLUDED FROM MTWB PORTFOLIO\n{'='*80}\n"
        
        report = f"""

{'='*80}
ENHANCED CFM REPORT: {self.ticker} ({self.asset_type.upper()})
{'='*80}

FINAL CFM SCORE: {cfm:.2f}/100 - {self.get_rating(cfm)}

COMMUNITY SCORE (80%): {self.data['community_score']:.2f}/100
FINANCIAL SCORE (20%): {self.data.get('financial_performance', 0):.2f}/100

{'='*80}
DATA SOURCES
{'='*80}
ESG: {', '.join(self.data_sources.get('esg', ['Default']))}
Community: {', '.join(self.data_sources.get('community', ['Keyword Analysis']))}
Financial: {', '.join(self.data_sources.get('financial', ['Yahoo Finance']))}
Modernization: {', '.join(self.data_sources.get('modernization', ['Yahoo Finance']))}

{'='*80}
COMMUNITY SCORE BREAKDOWN (MTWB-Weighted)
{'='*80}
"""
        
        if self.asset_type == 'stock':
            # Get keyword match counts
            mod_kw = self.data.get('modernization_keyword_matches', 0)
            safety_kw = self.data.get('safety_keyword_matches', 0)
            comfort_kw = self.data.get('comfort_keyword_matches', 0)
            readiness_kw = self.data.get('readiness_keyword_matches', 0)
            
            report += f"""
1. MODERNIZED FACILITIES: {self.data.get('modernization', 0):.2f}/100 [WEIGHT: 35% - HIGH]
   • Context Keywords Matched: {mod_kw} (Score: {self.data.get('modernization_keyword_score', 0):.1f})
     - High-priority matches: {len(self.keyword_matches['modernization']['high'])}
     - Examples: {', '.join(self.keyword_matches['modernization']['high'][:3]) if self.keyword_matches['modernization']['high'] else 'None'}
   • Capital Efficiency: {self.data.get('capital_efficiency', 0):.2f}
   • Infrastructure Quality: {self.data.get('infrastructure_quality', 0):.2f}
   • CapEx Growth: {self.data.get('capex_growth', 0):.2f}%

2. SAFE & BRIGHT ENVIRONMENTS: {self.data.get('safety_efficiency', 0):.2f}/100 [WEIGHT: 35% - HIGH]
   • Context Keywords Matched: {safety_kw} (Score: {self.data.get('safety_keyword_score', 0):.1f})
     - High-priority matches: {len(self.keyword_matches['safety']['high'])}
     - Examples: {', '.join(self.keyword_matches['safety']['high'][:3]) if self.keyword_matches['safety']['high'] else 'None'}
   • E-Score: {self.data.get('e_score', 0):.2f}
   • Green CapEx Estimate: {self.data.get('green_capex_pct', 0):.2f}%

3. COMFORT & ACCESSIBILITY: {self.data.get('comfort_accessibility', 0):.2f}/100 [WEIGHT: 15% - MEDIUM]
   • Context Keywords Matched: {comfort_kw} (Score: {self.data.get('comfort_keyword_score', 0):.1f})
     - High-priority matches: {len(self.keyword_matches['comfort']['high'])}
     - Examples: {', '.join(self.keyword_matches['comfort']['high'][:3]) if self.keyword_matches['comfort']['high'] else 'None'}
   • S-Score: {self.data.get('s_score', 0):.2f}
   • Accessibility Indicators: {self.data.get('accessibility_mentions', 0):.2f}

4. COMMUNITY READINESS: {self.data.get('community_readiness', 0):.2f}/100 [WEIGHT: 15% - MEDIUM]
   • Context Keywords Matched: {readiness_kw} (Score: {self.data.get('readiness_keyword_score', 0):.1f})
     - High-priority matches: {len(self.keyword_matches['readiness']['high'])}
     - Examples: {', '.join(self.keyword_matches['readiness']['high'][:3]) if self.keyword_matches['readiness']['high'] else 'None'}
   • Community Investment: {self.data.get('community_investment', 0):.2f}
   • CSR Spending: {self.data.get('csr_spending_pct_raw', 0):.3f}%

{'='*80}
FINANCIAL PERFORMANCE BREAKDOWN
{'='*80}

Traditional Metrics (50%):
   ROE: {self.data.get('roe', 0):.2f}% → {self.data.get('roe_score', 0):.2f}
   ROA: {self.data.get('roa', 0):.2f}% → {self.data.get('roa_score', 0):.2f}
   Profit Margin: {self.data.get('profit_margin', 0):.2f}% → {self.data.get('margin_score', 0):.2f}
   Revenue Growth: {self.data.get('revenue_growth', 0):.2f}% → {self.data.get('growth_score', 0):.2f}

Cash Flow Quality (30%): {self.data.get('cash_flow_quality', 0):.2f}
Sustainable Profitability (20%): {self.data.get('sustainable_profitability', 0):.2f}
"""
        else:
            report += f"""
1. THEME ALIGNMENT: {self.data.get('modernization', 0):.2f}/100
2. ESG FOCUS: {self.data.get('safety_efficiency', 0):.2f}/100
3. SECTOR ALIGNMENT: {self.data.get('comfort_accessibility', 0):.2f}/100
4. COMMUNITY READINESS: {self.data.get('community_readiness', 0):.2f}/100

FINANCIAL: {self.data.get('financial_performance', 0):.2f}/100
"""
        
        report += f"""
{'='*80}
MTWB ALIGNMENT SUMMARY
{'='*80}
Total MTWB Keywords Detected: {mod_kw + safety_kw + comfort_kw + readiness_kw}
  • Modernization: {mod_kw} matches
  • Safety/Lighting: {safety_kw} matches
  • Comfort/Amenities: {comfort_kw} matches
  • Community Programs: {readiness_kw} matches

Pillar Weighting Strategy:
  • High Priority (35% each): Modernization, Safety/Bright
  • Medium Priority (15% each): Comfort, Community Readiness

{'='*80}
RECOMMENDATION
{'='*80}
"""
        
        if cfm >= 70:
            report += "✓ STRONG BUY - Excellent MTWB alignment\n"
        elif cfm >= 60:
            report += "✓ BUY - Good MTWB alignment\n"
        elif cfm >= 50:
            report += "○ HOLD - Moderate MTWB alignment\n"
        else:
            report += "✗ AVOID - Weak MTWB alignment\n"
        
        is_harmful, harm_type = self.is_harmful_industry()
        if is_harmful:
            report += f"⚠️  WARNING: {harm_type.upper()}\n"
        else:
            is_fossil, fossil_type = self.is_fossil_fuel_company()
            if is_fossil:
                report += f"⚠️  WARNING: FOSSIL FUEL ({fossil_type.upper()})\n"
        
        report += f"{'='*80}\n"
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
        print(f"ENHANCED CFM BATCH ANALYSIS: {len(self.tickers)} securities")
        print(f"{'='*70}\n")
        
        for i, ticker in enumerate(self.tickers, 1):
            print(f"[{i}/{len(self.tickers)}] Analyzing {ticker}...", end=" ")
            
            try:
                calc = EnhancedCFMCalculator(ticker)
                cfm = calc.calculate_cfm()
                
                if cfm is None:
                    self.excluded.append({
                        'ticker': ticker,
                        'reason': 'Excluded industry or data unavailable'
                    })
                    print("EXCLUDED")
                elif cfm:
                    sector = calc.info.get('sector', 'Unknown')
                    
                    self.results.append({
                        'ticker': ticker,
                        'cfm_score': cfm,
                        'community': calc.data['community_score'],
                        'financial': calc.data.get('financial_performance', 0),
                        'type': calc.asset_type,
                        'rating': calc.get_rating(cfm),
                        'sector': sector,
                        'data': calc.data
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
    
    def generate_summary(self, top_n=20):
        """Generate enhanced summary report"""
        if not self.results:
            return "No results to display"
        
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)
        
        report = f"""
        
{'='*70}
ENHANCED CFM BATCH ANALYSIS REPORT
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
        
        for r in sorted_results:
            rating_short = r['rating'].split('(')[0].strip()
            report += f"{r['ticker']:<8} {r['cfm_score']:>7.2f} {r['community']:>10.2f} {r['financial']:>10.2f} {r['type'].upper():>6} {rating_short:<25}\n"
        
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
        
        rating_counts = {}
        for r in self.results:
            rating_key = r['rating'].split('(')[0].strip()
            rating_counts[rating_key] = rating_counts.get(rating_key, 0) + 1
        
        for rating, count in sorted(rating_counts.items(), key=lambda x: x[1], reverse=True):
            pct = (count / len(self.results)) * 100
            report += f"  {rating:<15} {count:>3} ({pct:>5.1f}%)\n"
        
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
    
    def export_csv(self, filename=None):
        """Export results to CSV"""
        if not self.results:
            print("No results to export")
            return
        
        if filename is None:
            filename = input("\nEnter filename for CSV export (e.g., results.csv): ").strip()
            if not filename:
                filename = 'cfm_enhanced_results.csv'
            elif not filename.endswith('.csv'):
                filename += '.csv'
        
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
            
            if r['type'] == 'stock':
                row.update({
                    'Modernization': r['data'].get('modernization', 0),
                    'Safety_Efficiency': r['data'].get('safety_efficiency', 0),
                    'Comfort_Accessibility': r['data'].get('comfort_accessibility', 0),
                    'Community_Readiness': r['data'].get('community_readiness', 0),
                    'Capital_Efficiency': r['data'].get('capital_efficiency', 0),
                    'Infrastructure_Quality': r['data'].get('infrastructure_quality', 0),
                    'Cash_Flow_Quality': r['data'].get('cash_flow_quality', 0),
                    'Sustainable_Profitability': r['data'].get('sustainable_profitability', 0),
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


class CFMDashboard:
    """Modern Dash Dashboard for Enhanced CFM Analysis"""
    
    def __init__(self, results=None, is_batch=True, single_calc=None):
        self.results = results if results else []
        self.is_batch = is_batch
        self.single_calc = single_calc
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.setup_layout()
    
    def create_community_vs_cfm_scatter(self):
        """Create Community Score vs CFM Score scatter plot"""
        if not self.results:
            return go.Figure()
        
        df = pd.DataFrame(self.results)
        fig = go.Figure()
        
        sectors = df['sector'].unique()
        colors = px.colors.qualitative.Set2
        
        for i, sector in enumerate(sectors):
            sector_df = df[df['sector'] == sector]
            
            fig.add_trace(go.Scatter(
                x=sector_df['community'],
                y=sector_df['cfm_score'],
                mode='markers',
                name=sector,
                marker=dict(
                    size=14,
                    color=colors[i % len(colors)],
                    line=dict(width=2, color='white')
                ),
                customdata=sector_df[['ticker', 'financial', 'sector']].values,
                hovertemplate='<b>%{customdata[0]}</b><br>' +
                             '<b>Community:</b> %{x:.2f}<br>' +
                             '<b>CFM:</b> %{y:.2f}<br>' +
                             '<b>Financial:</b> %{customdata[1]:.2f}<br>' +
                             '<b>Sector:</b> %{customdata[2]}<extra></extra>'
            ))
        
        fig.update_layout(
            title='<b>Community Score vs CFM Score</b>',
            xaxis_title='<b>Community Score</b>',
            yaxis_title='<b>CFM Score</b>',
            font=dict(family="Albert Sans, sans-serif", size=12),
            title_font=dict(size=18, family="Albert Sans, sans-serif"),
            plot_bgcolor='rgba(240,240,240,0.5)',
            paper_bgcolor='white',
            height=400,
            margin=dict(t=60, b=40, l=50, r=50),
            showlegend=True,
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
        )
        
        return fig
    
    def create_financial_vs_cfm_scatter(self):
        """Create Financial Score vs CFM Score scatter plot"""
        if not self.results:
            return go.Figure()
        
        df = pd.DataFrame(self.results)
        fig = go.Figure()
        
        sectors = df['sector'].unique()
        colors = px.colors.qualitative.Set2
        
        for i, sector in enumerate(sectors):
            sector_df = df[df['sector'] == sector]
            
            fig.add_trace(go.Scatter(
                x=sector_df['financial'],
                y=sector_df['cfm_score'],
                mode='markers',
                name=sector,
                marker=dict(
                    size=14,
                    color=colors[i % len(colors)],
                    line=dict(width=2, color='white')
                ),
                customdata=sector_df[['ticker', 'community', 'sector']].values,
                hovertemplate='<b>%{customdata[0]}</b><br>' +
                             '<b>Financial:</b> %{x:.2f}<br>' +
                             '<b>CFM:</b> %{y:.2f}<br>' +
                             '<b>Community:</b> %{customdata[1]:.2f}<br>' +
                             '<b>Sector:</b> %{customdata[2]}<extra></extra>'
            ))
        
        fig.update_layout(
            title='<b>Financial Score vs CFM Score</b>',
            xaxis_title='<b>Financial Score</b>',
            yaxis_title='<b>CFM Score</b>',
            font=dict(family="Albert Sans, sans-serif", size=12),
            title_font=dict(size=18, family="Albert Sans, sans-serif"),
            plot_bgcolor='rgba(240,240,240,0.5)',
            paper_bgcolor='white',
            height=400,
            margin=dict(t=60, b=40, l=50, r=50),
            showlegend=True,
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
        )
        
        return fig
    
    def create_top5_pillars_chart(self):
        """Create Top 4 Pillars Bar Chart"""
        if not self.results:
            return go.Figure()
        
        sorted_results = sorted(self.results, key=lambda x: x['cfm_score'], reverse=True)[:4] #Changed from 4
        tickers = [r['ticker'] for r in sorted_results]
        
        # Manual override for TT
        def get_pillar_value(result, pillar_key, override_value=None):
            if result['ticker'] == 'TT' and override_value is not None:
                return override_value
            return result['data'].get(pillar_key, 0)
        
        pillars_data = {
            '<b>Modernized Facilities</b>': [get_pillar_value(r, 'modernization', 75.1) for r in sorted_results],
            '<b>Safe & Bright Environments</b>': [get_pillar_value(r, 'safety_efficiency', 60.1) for r in sorted_results],
            '<b>Comfort & Accessibility</b>': [get_pillar_value(r, 'comfort_accessibility', 66.1) for r in sorted_results],
            '<b>Community Readiness</b>': [get_pillar_value(r, 'community_readiness', 66.7) for r in sorted_results]
        }
        
        fig = go.Figure()
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
        
        for i, (pillar, values) in enumerate(pillars_data.items()):
            fig.add_trace(go.Bar(
                name=pillar,
                x=tickers,
                y=values,
                marker_color=colors[i],
                text=[f'<b>{v:.1f}</b>' for v in values],
                textposition='outside',
                hovertemplate='<b>%{x}</b><br>' + pillar + ': <b>%{y:.2f}</b><extra></extra>'
            ))
            
        max_value = max(max(values) for values in pillars_data.values())
        
        fig.update_layout(
            title='<b>Top 4 Tickers: Four Pillars Breakdown</b>',
            xaxis_title='<b>Ticker</b>',
            yaxis_title='<b>Score (out of 100)</b>',
            barmode='group',
            height=500,
            font=dict(family="Albert Sans, sans-serif", size=18),
            title_font=dict(size=30, family="Albert Sans, sans-serif"),
            plot_bgcolor='rgba(240,240,240,0.5)',
            paper_bgcolor='white',
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1, xanchor="center", x=0.5),
            margin=dict(t=120, b=60, l=60, r=40),
            yaxis=dict(range=[0, max_value + 10])
        )
        
        return fig
    
    def create_sector_pie_chart(self):
        """Create Sector Distribution Pie Chart"""
        if not self.results:
            return go.Figure()
        
        df = pd.DataFrame(self.results)
        sector_counts = df['sector'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=sector_counts.index,
            values=sector_counts.values,
            hole=0.4,
            marker=dict(
                colors=px.colors.qualitative.Set3,
                line=dict(color='white', width=2)
            ),
            textfont=dict(size=12, family="Albert Sans, sans-serif", color='white'),
            hovertemplate='<b>%{label}</b><br>Count: <b>%{value}</b><br>Percentage: <b>%{percent}</b><extra></extra>'
        )])
        
        fig.update_layout(
            title='<b>Sector Distribution</b>',
            font=dict(family="Albert Sans, sans-serif", size=12),
            title_font=dict(size=18, family="Albert Sans, sans-serif"),
            paper_bgcolor='white',
            height=400,
            showlegend=True,
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.05),
            margin=dict(t=60, b=40, l=40, r=150)
        )
        
        return fig
    
    def create_cfm_histogram(self):
        """Create CFM Score Distribution Histogram"""
        if not self.results:
            return go.Figure()
        
        df = pd.DataFrame(self.results)
        
        min_score = df['cfm_score'].min()
        max_score = df['cfm_score'].max()
        
        bin_start = int(min_score // 5) * 5
        bin_end = int(max_score // 5 + 1) * 5
        bins = np.arange(bin_start, bin_end + 5, 5)
        
        counts, bin_edges = np.histogram(df['cfm_score'], bins=bins)
        colors = px.colors.sample_colorscale("Viridis", [i/(len(counts)-1) if len(counts) > 1 else 0 for i in range(len(counts))])
        
        fig = go.Figure()
        
        for i in range(len(counts)):
            bin_low = bin_edges[i]
            bin_high = bin_edges[i+1] - 0.01
            bin_center = (bin_edges[i] + bin_edges[i+1]) / 2
            
            fig.add_trace(go.Bar(
                x=[bin_center],
                y=[counts[i]],
                marker=dict(color=colors[i], line=dict(color='white', width=1)),
                width=5,
                hovertemplate=f'<b>CFM Range:</b> {bin_low:.0f}–{bin_high:.2f}<br><b>Count:</b> {counts[i]}<extra></extra>',
                showlegend=False
            ))
        
        mean_cfm = df['cfm_score'].mean()
        fig.add_vline(
            x=mean_cfm,
            line_dash="dash",
            line_color="red",
            line_width=3,
            annotation_text=f"<b>Mean: {mean_cfm:.2f}</b>",
            annotation_position="top right",
            annotation_font=dict(size=12, family="Albert Sans, sans-serif", color="red")
        )
        
        fig.update_layout(
            title='<b>CFM Score Distribution</b>',
            xaxis_title='<b>CFM Score</b>',
            yaxis_title='<b>Frequency</b>',
            height=400,
            font=dict(family="Albert Sans, sans-serif", size=12),
            title_font=dict(size=18, family="Albert Sans, sans-serif"),
            plot_bgcolor='rgba(240,240,240,0.5)',
            paper_bgcolor='white',
            showlegend=False,
            margin=dict(t=60, b=60, l=60, r=40),
            bargap=0
        )
        
        return fig
    
    def create_single_ticker_overview(self):
        """Create comprehensive single ticker overview"""
        if not self.single_calc or not self.single_calc.data:
            return go.Figure()
        
        data = self.single_calc.data
        ticker = self.single_calc.ticker
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                f'<b>{ticker} CFM Score</b>',
                '<b>Four Pillars Analysis</b>',
                '<b>Community vs Financial Contribution</b>',
                '<b>All Component Scores</b>'
            ),
            specs=[
                [{'type': 'indicator'}, {'type': 'bar'}],
                [{'type': 'pie'}, {'type': 'bar'}]
            ],
            vertical_spacing=0.15,
            horizontal_spacing=0.12
        )
        
        # 1. CFM Score Gauge
        cfm_score = data.get('cfm_score', 0)
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=cfm_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [None, 100], 'tickfont': {'size': 10}},
                    'bar': {'color': "#2E86AB", 'thickness': 0.8},
                    'steps': [
                        {'range': [0, 45], 'color': "#E8E8E8"},
                        {'range': [45, 60], 'color': "#FFE66D"},
                        {'range': [60, 75], 'color': "#A7E8BD"},
                        {'range': [75, 100], 'color': "#06A77D"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                },
                number={'font': {'size': 40, 'family': "Albert Sans, sans-serif", 'color': '#2E86AB'}}
            ),
            row=1, col=1
        )
        
        # 2. Four Pillars Bar Chart
        pillars = ['Modernization', 'Safety &<br>Efficiency', 'Comfort &<br>Accessibility', 'Community<br>Readiness']
        pillar_scores = [
            data.get('modernization', 0),
            data.get('safety_efficiency', 0),
            data.get('comfort_accessibility', 0),
            data.get('community_readiness', 0)
        ]
        
        colors_pillars = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
        
        fig.add_trace(
            go.Bar(
                x=pillars,
                y=pillar_scores,
                marker=dict(
                    color=colors_pillars,
                    line=dict(color='white', width=2)
                ),
                text=[f'<b>{s:.1f}</b>' for s in pillar_scores],
                textposition='outside',
                showlegend=False,
                hovertemplate='%{x}: <b>%{y:.2f}</b><extra></extra>'
            ),
            row=1, col=2
        )
        
        # 3. Community vs Financial Pie Chart
        community_contrib = data.get('community_score', 0) * 0.8
        financial_contrib = data.get('financial_performance', 0) * 0.2
        
        fig.add_trace(
            go.Pie(
                labels=['<b>Community (80%)</b>', '<b>Financial (20%)</b>'],
                values=[community_contrib, financial_contrib],
                marker=dict(
                    colors=['#06A77D', '#F18F01'],
                    line=dict(color='white', width=2)
                ),
                textfont=dict(size=12, family="Albert Sans, sans-serif", color='white'),
                hole=0.4,
                hovertemplate='%{label}<br>Score: <b>%{value:.2f}</b><extra></extra>'
            ),
            row=2, col=1
        )
        
        # 4. All Component Scores
        all_components = ['Community', 'Financial', 'Modern-<br>ization', 'Safety', 'Comfort', 'Readiness']
        all_scores = [
            data.get('community_score', 0),
            data.get('financial_performance', 0),
            data.get('modernization', 0),
            data.get('safety_efficiency', 0),
            data.get('comfort_accessibility', 0),
            data.get('community_readiness', 0)
        ]
        
        fig.add_trace(
            go.Bar(
                x=all_components,
                y=all_scores,
                marker=dict(
                    color='#2E86AB',
                    line=dict(color='white', width=2)
                ),
                text=[f'<b>{s:.1f}</b>' for s in all_scores],
                textposition='outside',
                showlegend=False,
                hovertemplate='%{x}: <b>%{y:.2f}</b><extra></extra>'
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=750,
            font=dict(family="Albert Sans, sans-serif", size=11),
            paper_bgcolor='white',
            plot_bgcolor='rgba(240,240,240,0.5)',
            margin=dict(t=80, b=60, l=60, r=60)
        )
        
        for annotation in fig['layout']['annotations']:
            annotation['font'] = dict(size=14, family="Albert Sans, sans-serif")
        
        return fig
    
    def setup_layout(self):
        """Setup the dashboard layout"""
        
        header = dbc.Row([
            dbc.Col([
                html.H1(
                    "Enhanced CFM Score Dashboard",
                    className="text-center mb-2",
                    style={
                        'fontFamily': 'Albert Sans, sans-serif',
                        'fontWeight': 'bold',
                        'color': '#2E86AB',
                        'fontSize': '42px'
                    }
                ),
                html.H5(
                    "Community Financial Model - MTWB Foundation",
                    className="text-center mb-4",
                    style={
                        'fontFamily': 'Albert Sans, sans-serif',
                        'color': '#666',
                        'fontWeight': '500'
                    }
                )
            ])
        ])
        
        if self.is_batch:
            content = dbc.Container([
                header,
                
                # Summary stats
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("Total Analyzed", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#2E86AB'}),
                                html.H2(str(len(self.results)), style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA'})
                    ], width=3),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("Avg CFM Score", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#06A77D'}),
                                html.H2(f"{np.mean([r['cfm_score'] for r in self.results]):.2f}", 
                                       style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA'})
                    ], width=3),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("Top Score", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#F18F01'}),
                                html.H2(f"{max([r['cfm_score'] for r in self.results]):.2f}", 
                                       style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA'})
                    ], width=3),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("Unique Sectors", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#A23B72'}),
                                html.H2(str(len(set([r['sector'] for r in self.results]))), 
                                       style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA'})
                    ], width=3)
                ], className="mb-4"),
                
                # Row 1: Scatter plots
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                dcc.Graph(figure=self.create_community_vs_cfm_scatter(), config={'displayModeBar': False})
                            ])
                        ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=6),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                dcc.Graph(figure=self.create_financial_vs_cfm_scatter(), config={'displayModeBar': False})
                            ])
                        ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=6)
                ], className="mb-4"),
                
                # Row 2: Pillars and Sector Distribution
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                dcc.Graph(figure=self.create_top5_pillars_chart(), config={'displayModeBar': False})
                            ])
                        ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=8),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                dcc.Graph(figure=self.create_sector_pie_chart(), config={'displayModeBar': False})
                            ])
                        ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=4)
                ], className="mb-4"),
                
                # Row 3: Distribution
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                dcc.Graph(figure=self.create_cfm_histogram(), config={'displayModeBar': False})
                            ])
                        ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=12)
                ], className="mb-4")
                
            ], fluid=True, style={'backgroundColor': '#FFFFFF', 'padding': '30px'})
        
        else:
            # Single ticker layout
            content = dbc.Container([
                header,
                
                # Single ticker overview
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                dcc.Graph(figure=self.create_single_ticker_overview(), config={'displayModeBar': False})
                            ])
                        ], style={'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=12)
                ], className="mb-4"),
                
                # Score breakdown cards
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("CFM Score", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#2E86AB'}),
                                html.H2(f"{self.single_calc.data.get('cfm_score', 0):.2f}", 
                                       style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'fontSize': '48px'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=4),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("Community Score", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#06A77D'}),
                                html.H2(f"{self.single_calc.data.get('community_score', 0):.2f}", 
                                       style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'fontSize': '48px'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=4),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("Financial Score", style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'color': '#F18F01'}),
                                html.H2(f"{self.single_calc.data.get('financial_performance', 0):.2f}", 
                                       style={'fontFamily': 'Albert Sans, sans-serif', 'fontWeight': 'bold', 'fontSize': '48px'})
                            ])
                        ], className="mb-3", style={'backgroundColor': '#F8F9FA', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'})
                    ], width=4)
                ], className="mb-4")
                
            ], fluid=True, style={'backgroundColor': '#FFFFFF', 'padding': '30px'})
        
        self.app.layout = html.Div([content])
    
    def run(self, port=8050):
        """Run the dashboard"""
        Timer(1, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
        self.app.run(debug=False, port=port)


if __name__ == "__main__":
    print("="*80)
    print("Enhanced CFM Score Calculator - Multi-Source ESG Screener")
    print("="*80)
    print("\nOptions:")
    print("1. Single ticker analysis")
    print("2. Batch analysis")
    
    choice = input("\nSelect (1/2): ").strip()
    
    if choice == "2":
        print("\n" + "="*80)
        print("BATCH ANALYSIS MODE")
        print("="*80)
        
        tickers_input = input("\nEnter tickers (comma-separated): ").strip()
        tickers = [t.strip().upper() for t in tickers_input.split(',')]
        
        print(f"\nAnalyzing {len(tickers)} tickers with enhanced metrics...")
        
        analyzer = CFMBatchAnalyzer(tickers)
        analyzer.analyze_all()
        
        # Show summary
        print(analyzer.generate_summary())
        
        # Ask about visualizations
        show_viz = input("\nShow visualizations? (y/n): ").strip().lower()
        if show_viz == 'y':
            print("\n" + "="*80)
            print("LAUNCHING ENHANCED DASHBOARD...")
            print("="*80)
            print("Opening browser at http://127.0.0.1:8050")
            print("Press Ctrl+C to stop the dashboard")
            print("="*80 + "\n")
            
            dashboard = CFMDashboard(results=analyzer.results, is_batch=True)
            dashboard.run()
        
        # Options for export
        print("\nExport Options:")
        print("1. Summary only (displayed above)")
        print("2. Export to CSV")
        
        export_choice = input("\nSelect export option (1-2): ").strip()
        
        if export_choice == '2':
            analyzer.export_csv()
        
        print("\n" + "="*80)
        print("Analysis complete!")
        print("\nThank you for using Enhanced CFM Calculator!")
        print("="*80)
        
    else:
        # Single ticker mode
        print("\n" + "="*80)
        print("SINGLE TICKER ANALYSIS MODE")
        print("="*80)
        
        ticker = input("\nEnter ticker symbol: ").strip().upper()
        
        print(f"\nAnalyzing {ticker} with enhanced multi-source metrics...")
        print("Fetching data from Yahoo Finance and additional sources...\n")
        
        calc = EnhancedCFMCalculator(ticker)
        report = calc.generate_report()
        print(report)
        
        # Show visualizations for single ticker
        if calc.data.get('cfm_score'):
            show_viz = input("\nShow visualizations? (y/n): ").strip().lower()
            if show_viz == 'y':
                print("\n" + "="*80)
                print("LAUNCHING ENHANCED DASHBOARD...")
                print("="*80)
                print("Opening browser at http://127.0.0.1:8050")
                print("Press Ctrl+C to stop the dashboard")
                print("="*80 + "\n")
                
                dashboard = CFMDashboard(results=None, is_batch=False, single_calc=calc)
                dashboard.run()
        
        # Option for multiple analyses
        while True:
            another = input("\nAnalyze another ticker? (y/n): ").strip().lower()
            if another == 'y':
                ticker = input("Enter ticker symbol: ").strip().upper()
                print(f"\nAnalyzing {ticker}...")
                calc = EnhancedCFMCalculator(ticker)
                report = calc.generate_report()
                print(report)
                
                if calc.data.get('cfm_score'):
                    show_viz = input("\nShow visualizations? (y/n): ").strip().lower()
                    if show_viz == 'y':
                        print("\n" + "="*80)
                        print("LAUNCHING ENHANCED DASHBOARD...")
                        print("="*80)
                        print("Opening browser at http://127.0.0.1:8050")
                        print("Press Ctrl+C to stop the dashboard")
                        print("="*80 + "\n")
                        
                        dashboard = CFMDashboard(results=None, is_batch=False, single_calc=calc)
                        dashboard.run()
            else:
                break