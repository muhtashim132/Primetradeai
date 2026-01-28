"""
Risk Analysis Module
Comprehensive risk metrics and portfolio analytics.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import config


class RiskAnalyzer:
    """
    Advanced risk metrics and analysis for trading performance.
    """
    
    def __init__(self, daily_stats: pd.DataFrame, merged_data: pd.DataFrame):
        """Initialize with processed data."""
        self.daily_stats = daily_stats.sort_values('date').copy()
        self.merged_data = merged_data.copy()
        self.metrics = {}
        
    def calculate_returns(self) -> pd.Series:
        """Calculate daily returns."""
        returns = self.daily_stats['total_pnl'].pct_change().replace([np.inf, -np.inf], 0).fillna(0)
        return returns
    
    def sharpe_ratio(self, returns: pd.Series = None, risk_free_rate: float = None) -> float:
        """Calculate Sharpe Ratio."""
        if returns is None:
            returns = self.calculate_returns()
        
        risk_free_rate = risk_free_rate or config.RISK_FREE_RATE
        daily_rf = risk_free_rate / config.TRADING_DAYS_PER_YEAR
        
        excess_returns = returns - daily_rf
        
        if excess_returns.std() == 0:
            return 0.0
        
        sharpe = np.sqrt(config.TRADING_DAYS_PER_YEAR) * excess_returns.mean() / excess_returns.std()
        return sharpe
    
    def sortino_ratio(self, returns: pd.Series = None, risk_free_rate: float = None) -> float:
        """Calculate Sortino Ratio (downside deviation)."""
        if returns is None:
            returns = self.calculate_returns()
        
        risk_free_rate = risk_free_rate or config.RISK_FREE_RATE
        daily_rf = risk_free_rate / config.TRADING_DAYS_PER_YEAR
        
        excess_returns = returns - daily_rf
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0
        
        sortino = np.sqrt(config.TRADING_DAYS_PER_YEAR) * excess_returns.mean() / downside_returns.std()
        return sortino
    
    def max_drawdown(self, cumulative_pnl: pd.Series = None) -> Dict:
        """Calculate Maximum Drawdown."""
        if cumulative_pnl is None:
            cumulative_pnl = self.daily_stats['cumulative_pnl']
        
        running_max = cumulative_pnl.cummax()
        drawdown = cumulative_pnl - running_max
        max_dd = drawdown.min()
        
        # Find drawdown period
        max_dd_idx = drawdown.idxmin()
        peak_idx = cumulative_pnl.loc[:max_dd_idx].idxmax()
        
        # Recovery
        recovery_idx = None
        if max_dd_idx < len(cumulative_pnl) - 1:
            recovery_data = cumulative_pnl.loc[max_dd_idx:]
            recovery_points = recovery_data[recovery_data >= cumulative_pnl.loc[peak_idx]]
            if len(recovery_points) > 0:
                recovery_idx = recovery_points.index[0]
        
        return {
            'max_drawdown': max_dd,
            'max_drawdown_pct': (max_dd / cumulative_pnl.loc[peak_idx] * 100) if cumulative_pnl.loc[peak_idx] != 0 else 0,
            'peak_date': self.daily_stats.loc[peak_idx, 'date'],
            'trough_date': self.daily_stats.loc[max_dd_idx, 'date'],
            'recovery_date': self.daily_stats.loc[recovery_idx, 'date'] if recovery_idx is not None else None,
            'drawdown_days': (self.daily_stats.loc[max_dd_idx, 'date'] - self.daily_stats.loc[peak_idx, 'date']).days
        }
    
    def value_at_risk(self, returns: pd.Series = None, confidence_level: float = 0.95) -> float:
        """Calculate Value at Risk (VaR)."""
        if returns is None:
            returns = self.calculate_returns()
        
        var = np.percentile(returns, (1 - confidence_level) * 100)
        return var
    
    def conditional_var(self, returns: pd.Series = None, confidence_level: float = 0.95) -> float:
        """Calculate Conditional Value at Risk (CVaR/Expected Shortfall)."""
        if returns is None:
            returns = self.calculate_returns()
        
        var = self.value_at_risk(returns, confidence_level)
        cvar = returns[returns <= var].mean()
        return cvar
    
    def calmar_ratio(self, cumulative_pnl: pd.Series = None) -> float:
        """Calculate Calmar Ratio (Return / Max Drawdown)."""
        if cumulative_pnl is None:
            cumulative_pnl = self.daily_stats['cumulative_pnl']
        
        total_return = cumulative_pnl.iloc[-1]
        max_dd_info = self.max_drawdown(cumulative_pnl)
        max_dd = abs(max_dd_info['max_drawdown'])
        
        if max_dd == 0:
            return 0.0
        
        calmar = total_return / max_dd
        return calmar
    
    def win_loss_ratio(self) -> Dict:
        """Calculate win/loss statistics."""
        trades = self.merged_data[self.merged_data['Closed PnL'] != 0].copy()
        
        winning_trades = trades[trades['Closed PnL'] > 0]
        losing_trades = trades[trades['Closed PnL'] < 0]
        
        avg_win = winning_trades['Closed PnL'].mean() if len(winning_trades) > 0 else 0
        avg_loss = abs(losing_trades['Closed PnL'].mean()) if len(losing_trades) > 0 else 0
        
        win_rate = len(winning_trades) / len(trades) * 100 if len(trades) > 0 else 0
        
        return {
            'total_trades': len(trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'win_loss_ratio': avg_win / avg_loss if avg_loss > 0 else 0,
            'largest_win': winning_trades['Closed PnL'].max() if len(winning_trades) > 0 else 0,
            'largest_loss': losing_trades['Closed PnL'].min() if len(losing_trades) > 0 else 0
        }
    
    def profit_factor(self) -> float:
        """Calculate Profit Factor (Gross Profit / Gross Loss)."""
        trades = self.merged_data[self.merged_data['Closed PnL'] != 0].copy()
        
        gross_profit = trades[trades['Closed PnL'] > 0]['Closed PnL'].sum()
        gross_loss = abs(trades[trades['Closed PnL'] < 0]['Closed PnL'].sum())
        
        if gross_loss == 0:
            return 0.0
        
        return gross_profit / gross_loss
    
    def expectancy(self) -> float:
        """Calculate trade expectancy."""
        wl_stats = self.win_loss_ratio()
        
        win_rate = wl_stats['win_rate'] / 100
        avg_win = wl_stats['avg_win']
        avg_loss = wl_stats['avg_loss']
        
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        return expectancy
    
    def kelly_criterion(self) -> float:
        """Calculate Kelly Criterion for optimal position sizing."""
        wl_stats = self.win_loss_ratio()
        
        win_rate = wl_stats['win_rate'] / 100
        win_loss_ratio = wl_stats['win_loss_ratio']
        
        if win_loss_ratio == 0:
            return 0.0
        
        kelly = win_rate - ((1 - win_rate) / win_loss_ratio)
        return max(0, kelly)  # Kelly should not be negative
    
    def analyze_by_sentiment(self) -> Dict:
        """Risk metrics broken down by sentiment."""
        print("\n" + "="*80)
        print("RISK ANALYSIS BY SENTIMENT")
        print("="*80)
        
        results = {}
        
        for sentiment in config.SENTIMENT_ORDER:
            sentiment_data = self.daily_stats[
                self.daily_stats['sentiment_class'] == sentiment
            ].copy()
            
            if len(sentiment_data) > 0:
                cumulative_pnl = sentiment_data['total_pnl'].cumsum()
                returns = sentiment_data['total_pnl'].pct_change().replace([np.inf, -np.inf], 0).fillna(0)
                
                results[sentiment] = {
                    'total_pnl': sentiment_data['total_pnl'].sum(),
                    'avg_pnl': sentiment_data['total_pnl'].mean(),
                    'volatility': sentiment_data['total_pnl'].std(),
                    'sharpe_ratio': self.sharpe_ratio(returns) if len(returns) > 1 else 0,
                    'sortino_ratio': self.sortino_ratio(returns) if len(returns) > 1 else 0,
                    'max_drawdown': self.max_drawdown(cumulative_pnl)['max_drawdown'] if len(cumulative_pnl) > 1 else 0,
                    'var_95': self.value_at_risk(returns, 0.95) if len(returns) > 0 else 0,
                    'cvar_95': self.conditional_var(returns, 0.95) if len(returns) > 0 else 0
                }
                
                print(f"\n{sentiment}:")
                print(f"  Total PnL: ${results[sentiment]['total_pnl']:,.2f}")
                print(f"  Volatility: ${results[sentiment]['volatility']:,.2f}")
                print(f"  Sharpe Ratio: {results[sentiment]['sharpe_ratio']:.4f}")
                print(f"  Max Drawdown: ${results[sentiment]['max_drawdown']:,.2f}")
        
        return results
    
    def rolling_risk_metrics(self, window: int = 30) -> pd.DataFrame:
        """Calculate rolling risk metrics."""
        df = self.daily_stats.copy()
        
        # Rolling Sharpe
        returns = df['total_pnl'].pct_change().replace([np.inf, -np.inf], 0).fillna(0)
        df['rolling_sharpe'] = returns.rolling(window=window).apply(
            lambda x: self.sharpe_ratio(pd.Series(x)) if len(x) > 1 else 0
        )
        
        # Rolling Volatility
        df['rolling_volatility'] = df['total_pnl'].rolling(window=window).std()
        
        # Rolling Max Drawdown
        df['rolling_max_dd'] = df['cumulative_pnl'].rolling(window=window).apply(
            lambda x: self.max_drawdown(pd.Series(x))['max_drawdown'] if len(x) > 1 else 0
        )
        
        return df
    
    def calculate_all_metrics(self) -> Dict:
        """Calculate comprehensive risk metrics."""
        print("\n" + "="*80)
        print("COMPREHENSIVE RISK ANALYSIS")
        print("="*80)
        
        returns = self.calculate_returns()
        
        # Core metrics
        self.metrics['sharpe_ratio'] = self.sharpe_ratio(returns)
        self.metrics['sortino_ratio'] = self.sortino_ratio(returns)
        self.metrics['calmar_ratio'] = self.calmar_ratio()
        
        # Drawdown analysis
        self.metrics['max_drawdown'] = self.max_drawdown()
        
        # VaR metrics
        for confidence in config.CONFIDENCE_INTERVALS:
            self.metrics[f'var_{int(confidence*100)}'] = self.value_at_risk(returns, confidence)
            self.metrics[f'cvar_{int(confidence*100)}'] = self.conditional_var(returns, confidence)
        
        # Win/Loss statistics
        self.metrics['win_loss_stats'] = self.win_loss_ratio()
        self.metrics['profit_factor'] = self.profit_factor()
        self.metrics['expectancy'] = self.expectancy()
        self.metrics['kelly_criterion'] = self.kelly_criterion()
        
        # Volatility
        self.metrics['volatility_daily'] = self.daily_stats['total_pnl'].std()
        self.metrics['volatility_annual'] = self.metrics['volatility_daily'] * np.sqrt(config.TRADING_DAYS_PER_YEAR)
        
        # Return metrics
        total_pnl = self.daily_stats['cumulative_pnl'].iloc[-1]
        self.metrics['total_pnl'] = total_pnl
        self.metrics['avg_daily_pnl'] = self.daily_stats['total_pnl'].mean()
        self.metrics['median_daily_pnl'] = self.daily_stats['total_pnl'].median()
        
        # Print summary
        print("\n--- OVERALL PERFORMANCE METRICS ---")
        print(f"Total PnL: ${self.metrics['total_pnl']:,.2f}")
        print(f"Avg Daily PnL: ${self.metrics['avg_daily_pnl']:,.2f}")
        print(f"Daily Volatility: ${self.metrics['volatility_daily']:,.2f}")
        print(f"Annual Volatility: ${self.metrics['volatility_annual']:,.2f}")
        
        print("\n--- RISK-ADJUSTED RETURNS ---")
        print(f"Sharpe Ratio: {self.metrics['sharpe_ratio']:.4f}")
        print(f"Sortino Ratio: {self.metrics['sortino_ratio']:.4f}")
        print(f"Calmar Ratio: {self.metrics['calmar_ratio']:.4f}")
        
        print("\n--- DRAWDOWN ANALYSIS ---")
        print(f"Max Drawdown: ${self.metrics['max_drawdown']['max_drawdown']:,.2f} ({self.metrics['max_drawdown']['max_drawdown_pct']:.2f}%)")
        print(f"Peak Date: {self.metrics['max_drawdown']['peak_date']}")
        print(f"Trough Date: {self.metrics['max_drawdown']['trough_date']}")
        print(f"Drawdown Duration: {self.metrics['max_drawdown']['drawdown_days']} days")
        
        print("\n--- VALUE AT RISK ---")
        print(f"VaR (95%): {self.metrics['var_95']:.4f}")
        print(f"CVaR (95%): {self.metrics['cvar_95']:.4f}")
        print(f"VaR (99%): {self.metrics['var_99']:.4f}")
        print(f"CVaR (99%): {self.metrics['cvar_99']:.4f}")
        
        print("\n--- WIN/LOSS STATISTICS ---")
        wl = self.metrics['win_loss_stats']
        print(f"Win Rate: {wl['win_rate']:.2f}%")
        print(f"Avg Win: ${wl['avg_win']:,.2f}")
        print(f"Avg Loss: ${wl['avg_loss']:,.2f}")
        print(f"Win/Loss Ratio: {wl['win_loss_ratio']:.2f}")
        print(f"Profit Factor: {self.metrics['profit_factor']:.2f}")
        print(f"Expectancy: ${self.metrics['expectancy']:,.2f}")
        print(f"Kelly Criterion: {self.metrics['kelly_criterion']:.2%}")
        
        # Sentiment-based analysis
        self.metrics['sentiment_risk'] = self.analyze_by_sentiment()
        
        print("\n" + "="*80)
        print("RISK ANALYSIS COMPLETE")
        print("="*80)
        
        return self.metrics
    
    def generate_risk_report(self) -> str:
        """Generate a formatted risk report."""
        if not self.metrics:
            self.calculate_all_metrics()
        
        report = []
        report.append("="*80)
        report.append("RISK ANALYSIS REPORT")
        report.append("="*80)
        
        report.append("\n📊 PERFORMANCE SUMMARY")
        report.append(f"Total PnL: ${self.metrics['total_pnl']:,.2f}")
        report.append(f"Average Daily PnL: ${self.metrics['avg_daily_pnl']:,.2f}")
        
        report.append("\n⚠️ RISK METRICS")
        report.append(f"Sharpe Ratio: {self.metrics['sharpe_ratio']:.4f} {'✓ Good' if self.metrics['sharpe_ratio'] > 1 else '⚠ Fair' if self.metrics['sharpe_ratio'] > 0.5 else '✗ Poor'}")
        report.append(f"Max Drawdown: ${self.metrics['max_drawdown']['max_drawdown']:,.2f}")
        report.append(f"Profit Factor: {self.metrics['profit_factor']:.2f} {'✓ Good' if self.metrics['profit_factor'] > 1.5 else '⚠ Fair' if self.metrics['profit_factor'] > 1 else '✗ Poor'}")
        
        report.append("\n🎯 TRADING EFFICIENCY")
        wl = self.metrics['win_loss_stats']
        report.append(f"Win Rate: {wl['win_rate']:.2f}%")
        report.append(f"Win/Loss Ratio: {wl['win_loss_ratio']:.2f}")
        report.append(f"Expected Value per Trade: ${self.metrics['expectancy']:,.2f}")
        
        return "\n".join(report)


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    risk_analyzer = RiskAnalyzer(data['daily_stats'], data['merged'])
    metrics = risk_analyzer.calculate_all_metrics()
    
    print("\n\n" + risk_analyzer.generate_risk_report())
