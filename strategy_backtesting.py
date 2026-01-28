"""
Strategy Backtesting Module
Test sentiment-based trading strategies on historical data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import config


class StrategyBacktester:
    """
    Backtest trading strategies based on sentiment signals.
    """
    
    def __init__(self, daily_stats: pd.DataFrame, initial_capital: float = None):
        """Initialize backtester."""
        self.daily_stats = daily_stats.sort_values('date').copy()
        self.initial_capital = initial_capital or config.INITIAL_CAPITAL
        self.results = {}
        
    def sentiment_contrarian_strategy(self) -> pd.DataFrame:
        """
        Contrarian Strategy: Buy in fear, sell in greed.
        """
        print("\n" + "="*80)
        print("BACKTESTING: CONTRARIAN STRATEGY")
        print("="*80)
        
        df = self.daily_stats.copy()
        
        # Generate signals
        df['signal'] = 0
        df.loc[df['sentiment_class'].isin(['Extreme Fear', 'Fear']), 'signal'] = 1  # Buy
        df.loc[df['sentiment_class'].isin(['Extreme Greed', 'Greed']), 'signal'] = -1  # Sell
        
        # Calculate strategy returns
        df['position'] = df['signal'].shift(1).fillna(0)  # Trade next day
        df['strategy_pnl'] = df['position'] * df['total_pnl']
        
        # Portfolio value
        df['portfolio_value'] = self.initial_capital + df['strategy_pnl'].cumsum()
        
        # Transaction costs
        df['trades'] = df['position'].diff().abs()
        df['transaction_costs'] = df['trades'] * self.initial_capital * config.TRANSACTION_COST
        df['net_portfolio_value'] = df['portfolio_value'] - df['transaction_costs'].cumsum()
        
        print(f"\nStrategy: Buy in Fear, Sell in Greed")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Final Portfolio Value: ${df['net_portfolio_value'].iloc[-1]:,.2f}")
        print(f"Total Return: ${df['net_portfolio_value'].iloc[-1] - self.initial_capital:,.2f}")
        print(f"Return %: {((df['net_portfolio_value'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%")
        print(f"Total Trades: {df['trades'].sum():.0f}")
        print(f"Transaction Costs: ${df['transaction_costs'].sum():,.2f}")
        
        self.results['contrarian'] = df
        return df
    
    def sentiment_momentum_strategy(self) -> pd.DataFrame:
        """
        Momentum Strategy: Follow the trend of sentiment.
        """
        print("\n" + "="*80)
        print("BACKTESTING: MOMENTUM STRATEGY")
        print("="*80)
        
        df = self.daily_stats.copy()
        
        # Generate signals based on sentiment momentum
        df['sentiment_change'] = df['sentiment_value'].diff()
        
        df['signal'] = 0
        df.loc[df['sentiment_change'] > 0, 'signal'] = 1  # Buy on sentiment increase
        df.loc[df['sentiment_change'] < 0, 'signal'] = -1  # Sell on sentiment decrease
        
        # Calculate strategy returns
        df['position'] = df['signal'].shift(1).fillna(0)
        df['strategy_pnl'] = df['position'] * df['total_pnl']
        
        # Portfolio value
        df['portfolio_value'] = self.initial_capital + df['strategy_pnl'].cumsum()
        
        # Transaction costs
        df['trades'] = df['position'].diff().abs()
        df['transaction_costs'] = df['trades'] * self.initial_capital * config.TRANSACTION_COST
        df['net_portfolio_value'] = df['portfolio_value'] - df['transaction_costs'].cumsum()
        
        print(f"\nStrategy: Follow Sentiment Momentum")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Final Portfolio Value: ${df['net_portfolio_value'].iloc[-1]:,.2f}")
        print(f"Total Return: ${df['net_portfolio_value'].iloc[-1] - self.initial_capital:,.2f}")
        print(f"Return %: {((df['net_portfolio_value'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%")
        print(f"Total Trades: {df['trades'].sum():.0f}")
        
        self.results['momentum'] = df
        return df
    
    def sentiment_threshold_strategy(self, buy_threshold: int = 25, sell_threshold: int = 75) -> pd.DataFrame:
        """
        Threshold Strategy: Buy below threshold, sell above threshold.
        """
        print("\n" + "="*80)
        print(f"BACKTESTING: THRESHOLD STRATEGY (Buy<{buy_threshold}, Sell>{sell_threshold})")
        print("="*80)
        
        df = self.daily_stats.copy()
        
        # Generate signals
        df['signal'] = 0
        df.loc[df['sentiment_value'] < buy_threshold, 'signal'] = 1  # Buy
        df.loc[df['sentiment_value'] > sell_threshold, 'signal'] = -1  # Sell
        
        # Calculate strategy returns
        df['position'] = df['signal'].shift(1).fillna(0)
        df['strategy_pnl'] = df['position'] * df['total_pnl']
        
        # Portfolio value
        df['portfolio_value'] = self.initial_capital + df['strategy_pnl'].cumsum()
        
        # Transaction costs
        df['trades'] = df['position'].diff().abs()
        df['transaction_costs'] = df['trades'] * self.initial_capital * config.TRANSACTION_COST
        df['net_portfolio_value'] = df['portfolio_value'] - df['transaction_costs'].cumsum()
        
        print(f"\nStrategy: Buy when sentiment < {buy_threshold}, Sell when > {sell_threshold}")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Final Portfolio Value: ${df['net_portfolio_value'].iloc[-1]:,.2f}")
        print(f"Total Return: ${df['net_portfolio_value'].iloc[-1] - self.initial_capital:,.2f}")
        print(f"Return %: {((df['net_portfolio_value'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%")
        print(f"Total Trades: {df['trades'].sum():.0f}")
        
        self.results[f'threshold_{buy_threshold}_{sell_threshold}'] = df
        return df
    
    def buy_and_hold_benchmark(self) -> pd.DataFrame:
        """
        Buy and hold benchmark strategy.
        """
        print("\n" + "="*80)
        print("BACKTESTING: BUY & HOLD BENCHMARK")
        print("="*80)
        
        df = self.daily_stats.copy()
        
        # Always hold position
        df['signal'] = 1
        df['position'] = 1
        df['strategy_pnl'] = df['total_pnl']
        
        # Portfolio value
        df['portfolio_value'] = self.initial_capital + df['strategy_pnl'].cumsum()
        df['net_portfolio_value'] = df['portfolio_value']  # No transaction costs
        
        print(f"\nStrategy: Buy & Hold")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Final Portfolio Value: ${df['net_portfolio_value'].iloc[-1]:,.2f}")
        print(f"Total Return: ${df['net_portfolio_value'].iloc[-1] - self.initial_capital:,.2f}")
        print(f"Return %: {((df['net_portfolio_value'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%")
        
        self.results['buy_hold'] = df
        return df
    
    def sentiment_regime_strategy(self) -> pd.DataFrame:
        """
        Trade only in specific sentiment regimes.
        """
        print("\n" + "="*80)
        print("BACKTESTING: SENTIMENT REGIME STRATEGY")
        print("="*80)
        
        df = self.daily_stats.copy()
        
        # Only trade in Fear regime (historically better performance)
        df['signal'] = 0
        df.loc[df['sentiment_class'].isin(['Fear', 'Extreme Fear']), 'signal'] = 1
        
        # Calculate strategy returns
        df['position'] = df['signal'].shift(1).fillna(0)
        df['strategy_pnl'] = df['position'] * df['total_pnl']
        
        # Portfolio value
        df['portfolio_value'] = self.initial_capital + df['strategy_pnl'].cumsum()
        
        # Transaction costs
        df['trades'] = df['position'].diff().abs()
        df['transaction_costs'] = df['trades'] * self.initial_capital * config.TRANSACTION_COST
        df['net_portfolio_value'] = df['portfolio_value'] - df['transaction_costs'].cumsum()
        
        print(f"\nStrategy: Trade Only in Fear Regime")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Final Portfolio Value: ${df['net_portfolio_value'].iloc[-1]:,.2f}")
        print(f"Total Return: ${df['net_portfolio_value'].iloc[-1] - self.initial_capital:,.2f}")
        print(f"Return %: {((df['net_portfolio_value'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%")
        print(f"Days Traded: {df['position'].sum():.0f}")
        
        self.results['regime'] = df
        return df
    
    def calculate_strategy_metrics(self, strategy_df: pd.DataFrame) -> Dict:
        """Calculate performance metrics for a strategy."""
        returns = strategy_df['net_portfolio_value'].pct_change().replace([np.inf, -np.inf], 0).fillna(0)
        
        # Total return
        total_return = ((strategy_df['net_portfolio_value'].iloc[-1] / self.initial_capital) - 1) * 100
        
        # Annualized return
        days = len(strategy_df)
        years = days / config.TRADING_DAYS_PER_YEAR
        annualized_return = ((strategy_df['net_portfolio_value'].iloc[-1] / self.initial_capital) ** (1/years) - 1) * 100 if years > 0 else 0
        
        # Volatility
        volatility = returns.std() * np.sqrt(config.TRADING_DAYS_PER_YEAR) * 100
        
        # Sharpe Ratio
        excess_returns = returns - (config.RISK_FREE_RATE / config.TRADING_DAYS_PER_YEAR)
        sharpe = np.sqrt(config.TRADING_DAYS_PER_YEAR) * excess_returns.mean() / returns.std() if returns.std() > 0 else 0
        
        # Max Drawdown
        cumulative = strategy_df['net_portfolio_value']
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max * 100
        max_drawdown = drawdown.min()
        
        # Win rate (days with positive returns)
        win_rate = (returns > 0).sum() / len(returns) * 100
        
        return {
            'total_return_pct': total_return,
            'annualized_return_pct': annualized_return,
            'volatility_pct': volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown_pct': max_drawdown,
            'win_rate_pct': win_rate,
            'total_trades': strategy_df['trades'].sum() if 'trades' in strategy_df.columns else 0,
            'final_value': strategy_df['net_portfolio_value'].iloc[-1]
        }
    
    def compare_strategies(self) -> pd.DataFrame:
        """Compare all tested strategies."""
        print("\n" + "="*80)
        print("STRATEGY COMPARISON")
        print("="*80)
        
        comparison = []
        
        for strategy_name, strategy_df in self.results.items():
            metrics = self.calculate_strategy_metrics(strategy_df)
            metrics['strategy'] = strategy_name
            comparison.append(metrics)
        
        comparison_df = pd.DataFrame(comparison)
        comparison_df = comparison_df.sort_values('total_return_pct', ascending=False)
        
        print("\n" + "="*80)
        print(f"{'Strategy':<25} {'Return %':<12} {'Sharpe':<10} {'Max DD %':<12} {'Trades':<10}")
        print("="*80)
        
        for _, row in comparison_df.iterrows():
            print(f"{row['strategy']:<25} {row['total_return_pct']:>10.2f}% {row['sharpe_ratio']:>9.2f} "
                  f"{row['max_drawdown_pct']:>10.2f}% {row['total_trades']:>9.0f}")
        
        print("="*80)
        
        # Best strategy
        best_strategy = comparison_df.iloc[0]
        print(f"\n🏆 BEST STRATEGY: {best_strategy['strategy']}")
        print(f"   Total Return: {best_strategy['total_return_pct']:.2f}%")
        print(f"   Sharpe Ratio: {best_strategy['sharpe_ratio']:.2f}")
        print(f"   Max Drawdown: {best_strategy['max_drawdown_pct']:.2f}%")
        
        return comparison_df
    
    def run_all_strategies(self) -> Dict:
        """Run all backtesting strategies."""
        print("\n" + "="*80)
        print("STRATEGY BACKTESTING SUITE")
        print("="*80)
        
        # Run strategies
        self.buy_and_hold_benchmark()
        self.sentiment_contrarian_strategy()
        self.sentiment_momentum_strategy()
        self.sentiment_threshold_strategy(25, 75)
        self.sentiment_threshold_strategy(20, 80)
        self.sentiment_regime_strategy()
        
        # Compare
        comparison = self.compare_strategies()
        
        print("\n" + "="*80)
        print("BACKTESTING COMPLETE")
        print("="*80)
        
        return {
            'results': self.results,
            'comparison': comparison
        }
    
    def export_results(self, filepath: str):
        """Export backtesting results."""
        comparison = []
        
        for strategy_name, strategy_df in self.results.items():
            metrics = self.calculate_strategy_metrics(strategy_df)
            metrics['strategy'] = strategy_name
            comparison.append(metrics)
        
        comparison_df = pd.DataFrame(comparison)
        comparison_df.to_csv(filepath, index=False)
        
        print(f"\n✓ Backtest results exported to {filepath}")


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    backtester = StrategyBacktester(data['daily_stats'], initial_capital=10000)
    results = backtester.run_all_strategies()
    
    backtester.export_results(config.OUTPUT_DIR + '/backtest_results.csv')
