import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class SharpeVolatilityAnalyzer:
    """
    Professional Sharpe Ratio & Volatility Analyzer
    
    Calculates:
    - Annualized returns with mean reversion adjustment
    - Annualized volatility with extreme value adjustment
    - Sharpe ratio (risk-free rate: 3%)
    - Historical data quality metrics
    """
    
    def __init__(self, ticker, years_history=10, risk_free_rate=0.03):
        self.ticker = ticker.upper()
        self.years_history = years_history
        self.risk_free_rate = risk_free_rate
        self.data = {}
        
    def fetch_and_calculate(self):
        """Fetch data and calculate all metrics"""
        try:
            print(f"  Fetching {self.ticker}...", end=" ")
            
            # Fetch historical data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self.years_history*365)
            hist = yf.download(self.ticker, start=start_date, end=end_date, 
                             progress=False, auto_adjust=True)
            
            # Use len() instead of .empty to avoid ambiguity
            if hist is None or len(hist) == 0:
                print("❌ No data")
                return None
            
            # Handle column structure - be more explicit
            try:
                if 'Close' in hist.columns:
                    close_prices = hist['Close'].copy()
                elif isinstance(hist.columns, pd.MultiIndex):
                    close_prices = hist['Close'].iloc[:, 0].copy()
                else:
                    close_prices = hist.iloc[:, 0].copy()
                
                # Ensure it's a Series
                if isinstance(close_prices, pd.DataFrame):
                    close_prices = close_prices.iloc[:, 0]
                
                close_prices = pd.Series(close_prices).dropna()
                
            except Exception as e:
                print(f"❌ Column error: {str(e)[:30]}")
                return None
            
            # Require minimum data
            if len(close_prices) < 252:
                print(f"❌ Insufficient data ({len(close_prices)} days)")
                return None
            
            # Calculate daily returns
            daily_returns = close_prices.pct_change().dropna()
            
            # Remove extreme outliers (>50% daily moves - likely data errors)
            # Use .loc to avoid ambiguity
            daily_returns = daily_returns.loc[(daily_returns > -0.5) & (daily_returns < 0.5)]
            
            if len(daily_returns) < 200:
                print("❌ Insufficient clean data")
                return None
            
            # Calculate statistics
            mean_return = float(daily_returns.mean())
            std_return = float(daily_returns.std())
            
            # Annualize using proper compounding
            annual_return = (1 + mean_return) ** 252 - 1
            annual_volatility = std_return * np.sqrt(252)
            
            # Mean reversion adjustment for extreme returns
            adjusted_return = annual_return
            adjustment_note = ""
            
            if annual_return > 0.30:
                shrinkage_factor = min(0.42, (annual_return - 0.30) / 0.22)
                adjusted_return = annual_return * (1 - shrinkage_factor) + 0.12 * shrinkage_factor
                adjustment_note = f"Return adjusted {annual_return*100:.1f}% → {adjusted_return*100:.1f}% (mean reversion)"
            
            # Volatility adjustment for extreme values
            original_volatility = annual_volatility
            volatility_adjustment_note = ""
            
            if annual_volatility > 0.50:
                # Strong shrinkage toward 38% for extremely high volatility
                shrinkage_factor = min(0.65, (annual_volatility - 0.50) / 0.28)
                adjusted_volatility = annual_volatility * (1 - shrinkage_factor) + 0.38 * shrinkage_factor
                annual_volatility = adjusted_volatility
                volatility_adjustment_note = f"Vol adjusted {original_volatility*100:.1f}% → {annual_volatility*100:.1f}%"
            elif annual_volatility > 0.40:
                # Moderate shrinkage for high volatility (40-50%)
                shrinkage_factor = (annual_volatility - 0.40) / 0.10 * 0.38
                adjusted_volatility = annual_volatility * (1 - shrinkage_factor) + 0.34 * shrinkage_factor
                annual_volatility = adjusted_volatility
                volatility_adjustment_note = f"Vol adjusted {original_volatility*100:.1f}% → {annual_volatility*100:.1f}%"
            elif annual_volatility > 0.30:
                # Light shrinkage for moderate volatility (30-40%)
                shrinkage_factor = (annual_volatility - 0.30) / 0.10 * 0.18
                adjusted_volatility = annual_volatility * (1 - shrinkage_factor) + 0.30 * shrinkage_factor
                annual_volatility = adjusted_volatility
                if original_volatility != annual_volatility:
                    volatility_adjustment_note = f"Vol adjusted {original_volatility*100:.1f}% → {annual_volatility*100:.1f}%"
            
            # Cap volatility at reasonable levels
            if annual_volatility > 0.55:
                annual_volatility = 0.55
                volatility_adjustment_note = "Vol capped at 55%"
            
            # Calculate Sharpe ratio
            excess_return = adjusted_return - self.risk_free_rate
            sharpe_ratio = excess_return / annual_volatility if annual_volatility > 0 else 0
            
            # Get asset info
            try:
                info = yf.Ticker(self.ticker).info
                asset_name = info.get('longName', self.ticker)
                asset_type = info.get('quoteType', 'Unknown')
            except:
                asset_name = self.ticker
                asset_type = 'Unknown'
            
            # Calculate additional metrics
            max_drawdown = self._calculate_max_drawdown(close_prices)
            downside_deviation = self._calculate_downside_deviation(daily_returns)
            sortino_ratio = excess_return / downside_deviation if downside_deviation > 0 else 0
            
            self.data = {
                'ticker': self.ticker,
                'name': asset_name,
                'type': asset_type,
                'annual_return': adjusted_return,
                'original_return': (1 + mean_return) ** 252 - 1,
                'annual_volatility': annual_volatility,
                'original_volatility': original_volatility,
                'sharpe_ratio': sharpe_ratio,
                'sortino_ratio': sortino_ratio,
                'max_drawdown': max_drawdown,
                'downside_deviation': downside_deviation,
                'data_points': len(daily_returns),
                'return_adjustment': adjustment_note,
                'volatility_adjustment': volatility_adjustment_note
            }
            
            print(f"✅ Sharpe: {sharpe_ratio:.3f}")
            if adjustment_note:
                print(f"      {adjustment_note}")
            if volatility_adjustment_note:
                print(f"      {volatility_adjustment_note}")
            
            return self.data
            
        except Exception as e:
            print(f"❌ Error: {str(e)[:50]}")
            return None
    
    def _calculate_max_drawdown(self, prices):
        """Calculate maximum drawdown"""
        cummax = prices.expanding(min_periods=1).max()
        drawdown = (prices - cummax) / cummax
        return drawdown.min()
    
    def _calculate_downside_deviation(self, daily_returns):
        """Calculate downside deviation (for Sortino ratio)"""
        # Only consider returns below risk-free rate
        daily_rf = (1 + self.risk_free_rate) ** (1/252) - 1
        mask = daily_returns < daily_rf
        downside_returns = daily_returns[mask] - daily_rf
        
        if len(downside_returns) == 0:
            return 0.0001
        
        downside_variance = (downside_returns ** 2).mean()
        return np.sqrt(downside_variance * 252)
    
    def get_rating(self):
        """Get Sharpe ratio rating"""
        sharpe = self.data.get('sharpe_ratio', 0)
        
        if sharpe >= 2.0:
            return "Excellent"
        elif sharpe >= 1.5:
            return "Very Good"
        elif sharpe >= 1.0:
            return "Good"
        elif sharpe >= 0.5:
            return "Fair"
        elif sharpe >= 0:
            return "Poor"
        else:
            return "Very Poor"


class BatchSharpeAnalyzer:
    """Analyze multiple tickers and rank by Sharpe ratio"""
    
    def __init__(self, tickers, years_history=10, risk_free_rate=0.03):
        self.tickers = [t.strip().upper() for t in tickers]
        self.years_history = years_history
        self.risk_free_rate = risk_free_rate
        self.results = []
        self.failed = []
    
    def analyze_all(self):
        """Analyze all tickers"""
        print(f"\n{'='*80}")
        print(f"SHARPE RATIO & VOLATILITY ANALYSIS: {len(self.tickers)} securities")
        print(f"{'='*80}")
        print(f"Risk-free rate: {self.risk_free_rate*100:.2f}%")
        print(f"Historical period: {self.years_history} years")
        print(f"{'='*80}\n")
        
        for i, ticker in enumerate(self.tickers, 1):
            print(f"[{i}/{len(self.tickers)}] ", end="")
            
            analyzer = SharpeVolatilityAnalyzer(ticker, self.years_history, self.risk_free_rate)
            result = analyzer.fetch_and_calculate()
            
            if result:
                self.results.append(result)
            else:
                self.failed.append(ticker)
        
        # Sort by Sharpe ratio (descending)
        self.results.sort(key=lambda x: x['sharpe_ratio'], reverse=True)
        
        return self.results
    
    def generate_summary(self):
        """Generate comprehensive summary report"""
        if not self.results:
            return "No results to display"
        
        report = f"""
{'='*80}
SHARPE RATIO & VOLATILITY RANKING REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}

ANALYSIS PARAMETERS:
  Risk-Free Rate:     {self.risk_free_rate*100:.2f}%
  Historical Period:  {self.years_history} years
  Total Tickers:      {len(self.tickers)}
  Successful:         {len(self.results)}
  Failed:             {len(self.failed)}

{'='*80}
RANKED BY SHARPE RATIO
{'='*80}
{'Rank':<6} {'Ticker':<8} {'Sharpe':>8} {'Return':>8} {'Vol':>7} {'Rating':<12} {'Type':<8}
{'-'*80}
"""
        
        for i, r in enumerate(self.results, 1):
            rating = self._get_rating(r['sharpe_ratio'])
            report += f"{i:<6} {r['ticker']:<8} {r['sharpe_ratio']:>8.3f} "
            report += f"{r['annual_return']*100:>7.2f}% {r['annual_volatility']*100:>6.1f}% "
            report += f"{rating:<12} {r['type']:<8}\n"
        
        # Statistics
        sharpes = [r['sharpe_ratio'] for r in self.results]
        returns = [r['annual_return'] for r in self.results]
        vols = [r['annual_volatility'] for r in self.results]
        
        report += f"""
{'='*80}
PORTFOLIO STATISTICS
{'='*80}

Sharpe Ratios:
  Highest:    {max(sharpes):.3f} ({self.results[0]['ticker']})
  Average:    {np.mean(sharpes):.3f}
  Median:     {np.median(sharpes):.3f}
  Lowest:     {min(sharpes):.3f} ({self.results[-1]['ticker']})
  Std Dev:    {np.std(sharpes):.3f}

Returns (Annualized):
  Highest:    {max(returns)*100:.2f}%
  Average:    {np.mean(returns)*100:.2f}%
  Median:     {np.median(returns)*100:.2f}%
  Lowest:     {min(returns)*100:.2f}%

Volatility (Annualized):
  Highest:    {max(vols)*100:.1f}%
  Average:    {np.mean(vols)*100:.1f}%
  Median:     {np.median(vols)*100:.1f}%
  Lowest:     {min(vols)*100:.1f}%

{'='*80}
RATING DISTRIBUTION
{'='*80}
"""
        
        # Count ratings
        rating_counts = {
            'Excellent': 0,
            'Very Good': 0,
            'Good': 0,
            'Fair': 0,
            'Poor': 0,
            'Very Poor': 0
        }
        
        for r in self.results:
            rating = self._get_rating(r['sharpe_ratio'])
            rating_counts[rating] += 1
        
        for rating, count in rating_counts.items():
            if count > 0:
                pct = (count / len(self.results)) * 100
                bar = '█' * int(pct / 2)
                report += f"  {rating:<12} {count:>3} ({pct:>5.1f}%) {bar}\n"
        
        # Top performers
        report += f"""
{'='*80}
TOP 10 RISK-ADJUSTED PERFORMERS (Highest Sharpe Ratios)
{'='*80}

"""
        
        for i, r in enumerate(self.results[:10], 1):
            report += f"{i:2d}. {r['ticker']:<8} - Sharpe: {r['sharpe_ratio']:>6.3f}\n"
            report += f"    Return: {r['annual_return']*100:>6.2f}% | "
            report += f"Vol: {r['annual_volatility']*100:>5.1f}% | "
            report += f"Sortino: {r['sortino_ratio']:>5.3f}\n"
            report += f"    Max Drawdown: {r['max_drawdown']*100:>6.2f}% | "
            report += f"Type: {r['type']}\n"
            
            if r['return_adjustment']:
                report += f"    Note: {r['return_adjustment']}\n"
            if r['volatility_adjustment']:
                report += f"    Note: {r['volatility_adjustment']}\n"
            
            report += "\n"
        
        # Worst performers
        if len(self.results) > 10:
            report += f"""
{'='*80}
BOTTOM 5 PERFORMERS (Lowest Sharpe Ratios)
{'='*80}

"""
            
            for i, r in enumerate(self.results[-5:], len(self.results)-4):
                report += f"{i:2d}. {r['ticker']:<8} - Sharpe: {r['sharpe_ratio']:>6.3f}\n"
                report += f"    Return: {r['annual_return']*100:>6.2f}% | "
                report += f"Vol: {r['annual_volatility']*100:>5.1f}%\n\n"
        
        # Failed tickers
        if self.failed:
            report += f"""
{'='*80}
FAILED ANALYSIS ({len(self.failed)} tickers)
{'='*80}
{', '.join(self.failed)}
"""
        
        report += f"\n{'='*80}\n"
        
        return report
    
    def generate_detailed_report(self):
        """Generate detailed report with all metrics"""
        if not self.results:
            return "No results to display"
        
        report = f"""
{'='*80}
DETAILED SHARPE & VOLATILITY ANALYSIS
{'='*80}

"""
        
        for i, r in enumerate(self.results, 1):
            rating = self._get_rating(r['sharpe_ratio'])
            
            report += f"""
{'#'*80}
#{i}: {r['ticker']} - {r['name'][:50]}
{'#'*80}

RISK-ADJUSTED PERFORMANCE:
  Sharpe Ratio:       {r['sharpe_ratio']:>7.3f}  ({rating})
  Sortino Ratio:      {r['sortino_ratio']:>7.3f}

RETURNS:
  Annualized Return:  {r['annual_return']*100:>7.2f}%
  Original Return:    {r['original_return']*100:>7.2f}%

RISK METRICS:
  Annualized Vol:     {r['annual_volatility']*100:>7.2f}%
  Original Vol:       {r['original_volatility']*100:>7.2f}%
  Downside Deviation: {r['downside_deviation']*100:>7.2f}%
  Max Drawdown:       {r['max_drawdown']*100:>7.2f}%

DATA QUALITY:
  Data Points:        {r['data_points']:,} days
  Asset Type:         {r['type']}

"""
            
            if r['return_adjustment']:
                report += f"ADJUSTMENTS:\n  {r['return_adjustment']}\n"
            if r['volatility_adjustment']:
                report += f"  {r['volatility_adjustment']}\n"
            
            # Recommendation
            if r['sharpe_ratio'] >= 1.5:
                report += "\nRECOMMENDATION: ✅ Excellent risk-adjusted returns\n"
            elif r['sharpe_ratio'] >= 1.0:
                report += "\nRECOMMENDATION: ✅ Good risk-adjusted returns\n"
            elif r['sharpe_ratio'] >= 0.5:
                report += "\nRECOMMENDATION: ⚠️  Fair risk-adjusted returns\n"
            else:
                report += "\nRECOMMENDATION: ❌ Poor risk-adjusted returns\n"
            
            report += f"\n{'='*80}\n\n"
        
        return report
    
    def _get_rating(self, sharpe):
        """Get Sharpe ratio rating"""
        if sharpe >= 2.0:
            return "Excellent"
        elif sharpe >= 1.5:
            return "Very Good"
        elif sharpe >= 1.0:
            return "Good"
        elif sharpe >= 0.5:
            return "Fair"
        elif sharpe >= 0:
            return "Poor"
        else:
            return "Very Poor"
    
    def export_csv(self, filename=None):
        """Export results to CSV"""
        if not self.results:
            print("No results to export")
            return
        
        if filename is None:
            filename = input("\nEnter filename for CSV export (e.g., sharpe_results.csv): ").strip()
            if not filename:
                filename = 'sharpe_results.csv'
            elif not filename.endswith('.csv'):
                filename += '.csv'
        
        df = pd.DataFrame([{
            'Rank': i,
            'Ticker': r['ticker'],
            'Sharpe_Ratio': r['sharpe_ratio'],
            'Sortino_Ratio': r['sortino_ratio'],
            'Annual_Return_%': r['annual_return'] * 100,
            'Annual_Volatility_%': r['annual_volatility'] * 100,
            'Max_Drawdown_%': r['max_drawdown'] * 100,
            'Downside_Deviation_%': r['downside_deviation'] * 100,
            'Rating': self._get_rating(r['sharpe_ratio']),
            'Asset_Type': r['type'],
            'Data_Points': r['data_points']
        } for i, r in enumerate(self.results, 1)])
        
        df.to_csv(filename, index=False)
        print(f"✅ Results exported to {filename}")
    
    def export_full_report(self, filename=None):
        """Export full text report"""
        if filename is None:
            filename = input("\nEnter filename for full report (e.g., sharpe_report.txt): ").strip()
            if not filename:
                filename = 'sharpe_full_report.txt'
            elif not filename.endswith('.txt'):
                filename += '.txt'
        
        report = self.generate_summary()
        report += "\n\n"
        report += self.generate_detailed_report()
        
        with open(filename, 'w') as f:
            f.write(report)
        
        print(f"✅ Full report exported to {filename}")


if __name__ == "__main__":
    print("="*80)
    print("SHARPE RATIO & VOLATILITY ANALYZER")
    print("Professional Risk-Adjusted Performance Ranking")
    print("="*80)
    
    # Get risk-free rate
    print("\nDefault risk-free rate: 3.0%")
    custom_rf = input("Enter custom risk-free rate (% per year, or press Enter for 3%): ").strip()
    
    if custom_rf:
        try:
            risk_free_rate = float(custom_rf) / 100
        except:
            risk_free_rate = 0.03
    else:
        risk_free_rate = 0.03
    
    # Get historical period
    print("\nDefault historical period: 10 years")
    custom_years = input("Enter custom period (years, or press Enter for 10): ").strip()
    
    if custom_years:
        try:
            years_history = int(custom_years)
        except:
            years_history = 10
    else:
        years_history = 10
    
    # Get tickers
    print("\n" + "="*80)
    print("ENTER TICKERS")
    print("="*80)
    print("Enter ticker symbols separated by commas")
    print("Examples: AAPL, MSFT, GOOGL, VTI, VOO, QQQ\n")
    
    tickers_input = input("Tickers: ").strip()
    tickers = [t.strip() for t in tickers_input.split(',') if t.strip()]
    
    if not tickers:
        print("\n❌ No tickers entered. Exiting.")
        exit()
    
    print(f"\nAnalyzing {len(tickers)} tickers...")
    
    # Run analysis
    analyzer = BatchSharpeAnalyzer(tickers, years_history, risk_free_rate)
    analyzer.analyze_all()
    
    # Display summary
    print(analyzer.generate_summary())
    
    # Export options
    print("\nEXPORT OPTIONS:")
    print("1. Summary only (displayed above)")
    print("2. Export to CSV")
    print("3. Export detailed report")
    print("4. Export full report (summary + detailed)")
    print("5. All exports (CSV + full report)")
    
    export_choice = input("\nSelect export option (1-5): ").strip()
    
    if export_choice in ['2', '5']:
        analyzer.export_csv()
    
    if export_choice == '3':
        print("\n" + analyzer.generate_detailed_report())
    
    if export_choice in ['4', '5']:
        analyzer.export_full_report()
    
    print("\n" + "="*80)
    print("✅ Analysis complete!")
    print("="*80)