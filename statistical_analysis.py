"""
Statistical Analysis Module
Advanced statistical tests and analysis for sentiment-performance relationships.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import (
    ttest_ind, f_oneway, kruskal, mannwhitneyu,
    pearsonr, spearmanr, chi2_contingency, normaltest
)
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
import pingouin as pg
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import config


class StatisticalAnalyzer:
    """
    Comprehensive statistical analysis suite for trading and sentiment data.
    """
    
    def __init__(self, daily_stats: pd.DataFrame, merged_data: pd.DataFrame):
        """Initialize with processed data."""
        self.daily_stats = daily_stats.copy()
        self.merged_data = merged_data.copy()
        self.results = {}
        
    def test_normality(self, data: pd.Series, name: str = "Data") -> Dict:
        """Test if data follows normal distribution."""
        stat, p_value = normaltest(data.dropna())
        
        result = {
            'test': 'D\'Agostino-Pearson',
            'statistic': stat,
            'p_value': p_value,
            'is_normal': p_value > config.ALPHA,
            'interpretation': 'Normal' if p_value > config.ALPHA else 'Not Normal'
        }
        
        return result
    
    def correlation_analysis(self) -> Dict:
        """Comprehensive correlation analysis between sentiment and performance."""
        print("\n" + "="*80)
        print("CORRELATION ANALYSIS")
        print("="*80)
        
        results = {}
        
        # Sentiment vs PnL correlations
        sentiment_vars = ['sentiment_value', 'sentiment_numeric']
        performance_vars = ['total_pnl', 'avg_pnl', 'win_rate', 'total_volume']
        
        for sent_var in sentiment_vars:
            for perf_var in performance_vars:
                if sent_var in self.daily_stats.columns and perf_var in self.daily_stats.columns:
                    data = self.daily_stats[[sent_var, perf_var]].dropna()
                    
                    # Pearson correlation
                    pearson_r, pearson_p = pearsonr(data[sent_var], data[perf_var])
                    
                    # Spearman correlation (non-parametric)
                    spearman_r, spearman_p = spearmanr(data[sent_var], data[perf_var])
                    
                    key = f"{sent_var}_vs_{perf_var}"
                    results[key] = {
                        'pearson_r': pearson_r,
                        'pearson_p': pearson_p,
                        'pearson_significant': pearson_p < config.ALPHA,
                        'spearman_r': spearman_r,
                        'spearman_p': spearman_p,
                        'spearman_significant': spearman_p < config.ALPHA,
                        'strength': self._interpret_correlation(abs(pearson_r))
                    }
                    
                    print(f"\n{sent_var} vs {perf_var}:")
                    print(f"  Pearson r = {pearson_r:.4f} (p = {pearson_p:.4f}) {'***' if pearson_p < 0.001 else '**' if pearson_p < 0.01 else '*' if pearson_p < 0.05 else 'ns'}")
                    print(f"  Spearman ρ = {spearman_r:.4f} (p = {spearman_p:.4f})")
        
        self.results['correlation'] = results
        return results
    
    def _interpret_correlation(self, r: float) -> str:
        """Interpret correlation strength."""
        if r < 0.3:
            return "Weak"
        elif r < 0.7:
            return "Moderate"
        else:
            return "Strong"
    
    def anova_analysis(self) -> Dict:
        """ANOVA: Test if PnL differs significantly across sentiment categories."""
        print("\n" + "="*80)
        print("ANOVA ANALYSIS")
        print("="*80)
        
        results = {}
        
        # Group data by sentiment
        groups = []
        group_names = []
        
        for sentiment in config.SENTIMENT_ORDER:
            group_data = self.daily_stats[
                self.daily_stats['sentiment_class'] == sentiment
            ]['total_pnl'].dropna()
            
            if len(group_data) > 0:
                groups.append(group_data)
                group_names.append(sentiment)
        
        if len(groups) >= 2:
            # Parametric ANOVA
            f_stat, p_value = f_oneway(*groups)
            
            results['anova'] = {
                'f_statistic': f_stat,
                'p_value': p_value,
                'significant': p_value < config.ALPHA,
                'interpretation': 'Significant differences exist' if p_value < config.ALPHA else 'No significant differences'
            }
            
            print(f"\nOne-Way ANOVA:")
            print(f"  F-statistic = {f_stat:.4f}")
            print(f"  p-value = {p_value:.6f} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")
            print(f"  Interpretation: {results['anova']['interpretation']}")
            
            # Non-parametric alternative: Kruskal-Wallis
            h_stat, kw_p_value = kruskal(*groups)
            
            results['kruskal_wallis'] = {
                'h_statistic': h_stat,
                'p_value': kw_p_value,
                'significant': kw_p_value < config.ALPHA
            }
            
            print(f"\nKruskal-Wallis Test (non-parametric):")
            print(f"  H-statistic = {h_stat:.4f}")
            print(f"  p-value = {kw_p_value:.6f}")
            
            # Post-hoc Tukey HSD test
            if p_value < config.ALPHA:
                try:
                    # Prepare data for Tukey HSD
                    tukey_data = []
                    tukey_groups = []
                    for name, group in zip(group_names, groups):
                        tukey_data.extend(group.values)
                        tukey_groups.extend([name] * len(group))
                    
                    tukey_result = pairwise_tukeyhsd(tukey_data, tukey_groups, alpha=config.ALPHA)
                    
                    results['tukey_hsd'] = {
                        'summary': str(tukey_result),
                        'reject': tukey_result.reject.tolist(),
                        'groups1': tukey_result.groupsunique[tukey_result._results_table['group1']].tolist(),
                        'groups2': tukey_result.groupsunique[tukey_result._results_table['group2']].tolist(),
                        'p_values': tukey_result.pvalues.tolist()
                    }
                    
                    print(f"\nTukey HSD Post-hoc Test:")
                    print(tukey_result)
                    
                except Exception as e:
                    print(f"  Could not perform Tukey HSD: {e}")
        
        self.results['anova'] = results
        return results
    
    def regression_analysis(self) -> Dict:
        """Multiple regression analysis."""
        print("\n" + "="*80)
        print("REGRESSION ANALYSIS")
        print("="*80)
        
        results = {}
        
        # Prepare data
        df = self.daily_stats.dropna(subset=['sentiment_value', 'total_pnl'])
        
        # Model 1: Simple linear regression
        X = df['sentiment_value'].values.reshape(-1, 1)
        X = sm.add_constant(X)
        y = df['total_pnl'].values
        
        model1 = sm.OLS(y, X).fit()
        results['simple_regression'] = {
            'r_squared': model1.rsquared,
            'adj_r_squared': model1.rsquared_adj,
            'f_statistic': model1.fvalue,
            'f_pvalue': model1.f_pvalue,
            'coefficients': model1.params.tolist(),
            'p_values': model1.pvalues.tolist(),
            'summary': str(model1.summary())
        }
        
        print("\nSimple Linear Regression (Sentiment → PnL):")
        print(f"  R² = {model1.rsquared:.4f}")
        print(f"  Adjusted R² = {model1.rsquared_adj:.4f}")
        print(f"  F-statistic = {model1.fvalue:.4f} (p = {model1.f_pvalue:.6f})")
        
        # Model 2: Multiple regression with additional features
        feature_cols = ['sentiment_value', 'total_volume', 'num_traders', 'buy_ratio']
        available_features = [col for col in feature_cols if col in df.columns]
        
        if len(available_features) > 1:
            df_multi = df[available_features + ['total_pnl']].dropna()
            X_multi = df_multi[available_features].values
            X_multi = sm.add_constant(X_multi)
            y_multi = df_multi['total_pnl'].values
            
            model2 = sm.OLS(y_multi, X_multi).fit()
            
            results['multiple_regression'] = {
                'features': available_features,
                'r_squared': model2.rsquared,
                'adj_r_squared': model2.rsquared_adj,
                'f_statistic': model2.fvalue,
                'f_pvalue': model2.f_pvalue,
                'coefficients': dict(zip(['const'] + available_features, model2.params.tolist())),
                'p_values': dict(zip(['const'] + available_features, model2.pvalues.tolist())),
                'summary': str(model2.summary())
            }
            
            print(f"\nMultiple Regression:")
            print(f"  Features: {', '.join(available_features)}")
            print(f"  R² = {model2.rsquared:.4f}")
            print(f"  Adjusted R² = {model2.rsquared_adj:.4f}")
            
            # Test for heteroscedasticity
            bp_test = het_breuschpagan(model2.resid, model2.model.exog)
            results['heteroscedasticity_test'] = {
                'lm_statistic': bp_test[0],
                'lm_pvalue': bp_test[1],
                'f_statistic': bp_test[2],
                'f_pvalue': bp_test[3],
                'homoscedastic': bp_test[1] > config.ALPHA
            }
            
            print(f"\n  Breusch-Pagan Test (Heteroscedasticity):")
            print(f"    p-value = {bp_test[1]:.4f} ({'Homoscedastic' if bp_test[1] > config.ALPHA else 'Heteroscedastic'})")
            
            # Durbin-Watson test for autocorrelation
            dw_stat = durbin_watson(model2.resid)
            results['autocorrelation_test'] = {
                'durbin_watson': dw_stat,
                'interpretation': 'Positive autocorrelation' if dw_stat < 1.5 else 'Negative autocorrelation' if dw_stat > 2.5 else 'No autocorrelation'
            }
            
            print(f"  Durbin-Watson Statistic: {dw_stat:.4f} ({results['autocorrelation_test']['interpretation']})")
        
        self.results['regression'] = results
        return results
    
    def sentiment_regime_analysis(self) -> Dict:
        """Analyze trading patterns across different sentiment regimes."""
        print("\n" + "="*80)
        print("SENTIMENT REGIME ANALYSIS")
        print("="*80)
        
        results = {}
        
        # Define regimes
        regimes = {
            'Fear Regime': ['Extreme Fear', 'Fear'],
            'Neutral Regime': ['Neutral'],
            'Greed Regime': ['Greed', 'Extreme Greed']
        }
        
        for regime_name, sentiments in regimes.items():
            regime_data = self.daily_stats[
                self.daily_stats['sentiment_class'].isin(sentiments)
            ]
            
            if len(regime_data) > 0:
                results[regime_name] = {
                    'days': len(regime_data),
                    'total_pnl': regime_data['total_pnl'].sum(),
                    'avg_daily_pnl': regime_data['total_pnl'].mean(),
                    'pnl_std': regime_data['total_pnl'].std(),
                    'win_rate': regime_data['win_rate'].mean(),
                    'avg_volume': regime_data['total_volume'].mean(),
                    'sharpe_ratio': (regime_data['total_pnl'].mean() / regime_data['total_pnl'].std()) if regime_data['total_pnl'].std() > 0 else 0
                }
                
                print(f"\n{regime_name}:")
                print(f"  Days: {results[regime_name]['days']}")
                print(f"  Total PnL: ${results[regime_name]['total_pnl']:,.2f}")
                print(f"  Avg Daily PnL: ${results[regime_name]['avg_daily_pnl']:,.2f}")
                print(f"  Win Rate: {results[regime_name]['win_rate']:.2f}%")
                print(f"  Sharpe Ratio: {results[regime_name]['sharpe_ratio']:.4f}")
        
        # Compare Fear vs Greed regimes
        fear_pnl = self.daily_stats[
            self.daily_stats['sentiment_class'].isin(regimes['Fear Regime'])
        ]['total_pnl'].values
        
        greed_pnl = self.daily_stats[
            self.daily_stats['sentiment_class'].isin(regimes['Greed Regime'])
        ]['total_pnl'].values
        
        if len(fear_pnl) > 0 and len(greed_pnl) > 0:
            # T-test
            t_stat, t_pvalue = ttest_ind(fear_pnl, greed_pnl)
            
            # Mann-Whitney U test (non-parametric)
            u_stat, u_pvalue = mannwhitneyu(fear_pnl, greed_pnl, alternative='two-sided')
            
            results['fear_vs_greed'] = {
                't_statistic': t_stat,
                't_pvalue': t_pvalue,
                'u_statistic': u_stat,
                'u_pvalue': u_pvalue,
                'significant_difference': t_pvalue < config.ALPHA,
                'fear_mean': np.mean(fear_pnl),
                'greed_mean': np.mean(greed_pnl),
                'difference': np.mean(greed_pnl) - np.mean(fear_pnl)
            }
            
            print(f"\n\nFear vs Greed Regime Comparison:")
            print(f"  Fear Mean PnL: ${np.mean(fear_pnl):,.2f}")
            print(f"  Greed Mean PnL: ${np.mean(greed_pnl):,.2f}")
            print(f"  Difference: ${results['fear_vs_greed']['difference']:,.2f}")
            print(f"  T-test p-value: {t_pvalue:.6f} {'***' if t_pvalue < 0.001 else '**' if t_pvalue < 0.01 else '*' if t_pvalue < 0.05 else 'ns'}")
        
        self.results['regime_analysis'] = results
        return results
    
    def time_series_analysis(self) -> Dict:
        """Analyze time series properties."""
        print("\n" + "="*80)
        print("TIME SERIES ANALYSIS")
        print("="*80)
        
        results = {}
        
        # Prepare time series
        ts_data = self.daily_stats.sort_values('date').set_index('date')
        
        # Autocorrelation analysis
        pnl_series = ts_data['total_pnl'].dropna()
        
        if len(pnl_series) > 30:
            from statsmodels.tsa.stattools import acf, pacf, adfuller
            
            # ACF and PACF
            acf_values = acf(pnl_series, nlags=20)
            pacf_values = pacf(pnl_series, nlags=20)
            
            results['autocorrelation'] = {
                'acf': acf_values.tolist(),
                'pacf': pacf_values.tolist()
            }
            
            # Augmented Dickey-Fuller test for stationarity
            adf_result = adfuller(pnl_series)
            results['stationarity'] = {
                'adf_statistic': adf_result[0],
                'p_value': adf_result[1],
                'is_stationary': adf_result[1] < config.ALPHA,
                'critical_values': adf_result[4]
            }
            
            print(f"\nAugmented Dickey-Fuller Test:")
            print(f"  ADF Statistic: {adf_result[0]:.4f}")
            print(f"  p-value: {adf_result[1]:.6f}")
            print(f"  Series is {'stationary' if adf_result[1] < config.ALPHA else 'non-stationary'}")
        
        self.results['time_series'] = results
        return results
    
    def trader_segment_analysis(self) -> Dict:
        """Analyze different trader segments."""
        print("\n" + "="*80)
        print("TRADER SEGMENT ANALYSIS")
        print("="*80)
        
        results = {}
        
        # Segment by PnL performance
        trader_pnl = self.merged_data.groupby('Account')['Closed PnL'].sum()
        
        profitable_traders = trader_pnl[trader_pnl > 0].index
        unprofitable_traders = trader_pnl[trader_pnl <= 0].index
        
        # Compare sentiment exposure
        for sentiment in config.SENTIMENT_ORDER:
            profitable_sentiment = self.merged_data[
                (self.merged_data['Account'].isin(profitable_traders)) &
                (self.merged_data['classification'] == sentiment)
            ]
            
            unprofitable_sentiment = self.merged_data[
                (self.merged_data['Account'].isin(unprofitable_traders)) &
                (self.merged_data['classification'] == sentiment)
            ]
            
            results[sentiment] = {
                'profitable_trades': len(profitable_sentiment),
                'unprofitable_trades': len(unprofitable_sentiment),
                'profitable_avg_size': profitable_sentiment['Size USD'].mean() if len(profitable_sentiment) > 0 else 0,
                'unprofitable_avg_size': unprofitable_sentiment['Size USD'].mean() if len(unprofitable_sentiment) > 0 else 0
            }
        
        self.results['trader_segments'] = results
        return results
    
    def run_all_tests(self) -> Dict:
        """Run complete statistical analysis suite."""
        print("\n" + "="*80)
        print("COMPREHENSIVE STATISTICAL ANALYSIS")
        print("="*80)
        
        # Run all analyses
        self.correlation_analysis()
        self.anova_analysis()
        self.regression_analysis()
        self.sentiment_regime_analysis()
        self.time_series_analysis()
        self.trader_segment_analysis()
        
        print("\n" + "="*80)
        print("STATISTICAL ANALYSIS COMPLETE")
        print("="*80)
        
        return self.results
    
    def export_results(self, filepath: str):
        """Export analysis results to file."""
        import json
        
        # Convert numpy types to Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            return obj
        
        results_serializable = convert_types(self.results)
        
        with open(filepath, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"\n✓ Results exported to {filepath}")


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    analyzer = StatisticalAnalyzer(data['daily_stats'], data['merged'])
    results = analyzer.run_all_tests()
    
    analyzer.export_results(config.OUTPUT_DIR + '/statistical_analysis.json')
