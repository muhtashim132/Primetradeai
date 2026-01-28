"""
Visualization Module
Professional visualizations for sentiment and trading analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import config


class Visualizer:
    """
    Create professional visualizations for analysis.
    """
    
    def __init__(self):
        """Initialize visualizer with style settings."""
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        self.figures = {}
        
    def plot_sentiment_distribution(self, sentiment_df: pd.DataFrame, save_path: str = None):
        """Plot sentiment distribution over time."""
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        # 1. Pie chart of sentiment categories
        sentiment_counts = sentiment_df['classification'].value_counts()
        colors = [config.SENTIMENT_COLORS.get(s, '#808080') for s in sentiment_counts.index]
        
        axes[0, 0].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                       colors=colors, startangle=90)
        axes[0, 0].set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
        
        # 2. Time series of sentiment score
        axes[0, 1].plot(sentiment_df['date'], sentiment_df['value'], linewidth=1, alpha=0.7)
        axes[0, 1].fill_between(sentiment_df['date'], 0, sentiment_df['value'], alpha=0.3)
        axes[0, 1].axhline(y=50, color='black', linestyle='--', label='Neutral')
        axes[0, 1].axhline(y=25, color='red', linestyle=':', label='Extreme Fear')
        axes[0, 1].axhline(y=75, color='green', linestyle=':', label='Extreme Greed')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Sentiment Score')
        axes[0, 1].set_title('Sentiment Score Over Time', fontsize=14, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Histogram of sentiment scores
        axes[1, 0].hist(sentiment_df['value'], bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(sentiment_df['value'].mean(), color='red', linestyle='--', 
                          label=f'Mean: {sentiment_df["value"].mean():.1f}')
        axes[1, 0].axvline(sentiment_df['value'].median(), color='green', linestyle='--',
                          label=f'Median: {sentiment_df["value"].median():.1f}')
        axes[1, 0].set_xlabel('Sentiment Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Sentiment Score Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Box plot by sentiment category
        sentiment_order = config.SENTIMENT_ORDER
        data_for_box = [sentiment_df[sentiment_df['classification'] == s]['value'].values 
                        for s in sentiment_order if s in sentiment_df['classification'].unique()]
        labels_for_box = [s for s in sentiment_order if s in sentiment_df['classification'].unique()]
        
        bp = axes[1, 1].boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
        for patch, sentiment in zip(bp['boxes'], labels_for_box):
            patch.set_facecolor(config.SENTIMENT_COLORS.get(sentiment, '#808080'))
        axes[1, 1].set_ylabel('Sentiment Score')
        axes[1, 1].set_title('Sentiment Scores by Category', fontsize=14, fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
            print(f"✓ Saved sentiment distribution to {save_path}")
        
        self.figures['sentiment_distribution'] = fig
        return fig
    
    def plot_performance_by_sentiment(self, daily_stats: pd.DataFrame, save_path: str = None):
        """Plot trading performance by sentiment."""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. PnL by Sentiment
        sentiment_pnl = daily_stats.groupby('sentiment_class')['total_pnl'].sum().sort_values()
        colors = ['red' if x < 0 else 'green' for x in sentiment_pnl.values]
        sentiment_pnl.plot(kind='barh', ax=axes[0, 0], color=colors, edgecolor='black')
        axes[0, 0].set_xlabel('Total PnL (USD)', fontweight='bold')
        axes[0, 0].set_title('Total PnL by Sentiment', fontsize=14, fontweight='bold')
        axes[0, 0].axvline(x=0, color='black', linestyle='--', linewidth=1)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Win Rate by Sentiment
        win_rate = daily_stats.groupby('sentiment_class')['win_rate'].mean().sort_values()
        win_rate.plot(kind='bar', ax=axes[0, 1], color='steelblue', edgecolor='black')
        axes[0, 1].set_ylabel('Win Rate (%)', fontweight='bold')
        axes[0, 1].set_title('Average Win Rate by Sentiment', fontsize=14, fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Trading Volume by Sentiment
        volume = daily_stats.groupby('sentiment_class')['total_volume'].sum() / 1e6
        volume.plot(kind='bar', ax=axes[0, 2], color='orange', edgecolor='black')
        axes[0, 2].set_ylabel('Volume (Million USD)', fontweight='bold')
        axes[0, 2].set_title('Trading Volume by Sentiment', fontsize=14, fontweight='bold')
        axes[0, 2].tick_params(axis='x', rotation=45)
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Sentiment vs Daily PnL Scatter
        scatter_data = daily_stats[daily_stats['total_pnl'].abs() < daily_stats['total_pnl'].quantile(0.95)]
        scatter = axes[1, 0].scatter(scatter_data['sentiment_value'], scatter_data['total_pnl'], 
                                    c=scatter_data['sentiment_value'], cmap='RdYlGn', 
                                    alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        axes[1, 0].set_xlabel('Sentiment Score', fontweight='bold')
        axes[1, 0].set_ylabel('Daily PnL (USD)', fontweight='bold')
        axes[1, 0].set_title('Sentiment vs Daily PnL', fontsize=14, fontweight='bold')
        axes[1, 0].axhline(y=0, color='black', linestyle='--', linewidth=1)
        axes[1, 0].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[1, 0], label='Sentiment')
        
        # 5. Cumulative PnL and Sentiment
        ax_twin = axes[1, 1].twinx()
        axes[1, 1].plot(daily_stats['date'], daily_stats['cumulative_pnl'], 
                       color='green', linewidth=2, label='Cumulative PnL')
        ax_twin.plot(daily_stats['date'], daily_stats['sentiment_value'],
                    color='blue', alpha=0.5, linewidth=1, label='Sentiment')
        axes[1, 1].set_xlabel('Date', fontweight='bold')
        axes[1, 1].set_ylabel('Cumulative PnL (USD)', color='green', fontweight='bold')
        ax_twin.set_ylabel('Sentiment Score', color='blue', fontweight='bold')
        axes[1, 1].set_title('Cumulative PnL & Sentiment Over Time', fontsize=14, fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Box plot of PnL by Sentiment
        sentiment_order = [s for s in config.SENTIMENT_ORDER if s in daily_stats['sentiment_class'].unique()]
        pnl_by_sentiment = [daily_stats[daily_stats['sentiment_class'] == s]['total_pnl'].values 
                           for s in sentiment_order]
        
        bp = axes[1, 2].boxplot(pnl_by_sentiment, labels=sentiment_order, patch_artist=True)
        for patch, sentiment in zip(bp['boxes'], sentiment_order):
            patch.set_facecolor(config.SENTIMENT_COLORS.get(sentiment, '#808080'))
        axes[1, 2].set_ylabel('Daily PnL (USD)', fontweight='bold')
        axes[1, 2].set_title('PnL Distribution by Sentiment', fontsize=14, fontweight='bold')
        axes[1, 2].tick_params(axis='x', rotation=45)
        axes[1, 2].axhline(y=0, color='red', linestyle='--', linewidth=1)
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
            print(f"✓ Saved performance analysis to {save_path}")
        
        self.figures['performance_by_sentiment'] = fig
        return fig
    
    def plot_risk_metrics(self, risk_metrics: Dict, save_path: str = None):
        """Plot risk metrics visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Risk-Adjusted Returns
        metrics_to_plot = {
            'Sharpe Ratio': risk_metrics.get('sharpe_ratio', 0),
            'Sortino Ratio': risk_metrics.get('sortino_ratio', 0),
            'Calmar Ratio': risk_metrics.get('calmar_ratio', 0)
        }
        
        colors_risk = ['green' if v > 0 else 'red' for v in metrics_to_plot.values()]
        axes[0, 0].bar(metrics_to_plot.keys(), metrics_to_plot.values(), 
                      color=colors_risk, edgecolor='black')
        axes[0, 0].set_ylabel('Ratio Value', fontweight='bold')
        axes[0, 0].set_title('Risk-Adjusted Return Metrics', fontsize=14, fontweight='bold')
        axes[0, 0].axhline(y=0, color='black', linestyle='--', linewidth=1)
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Win/Loss Statistics
        wl_stats = risk_metrics.get('win_loss_stats', {})
        win_loss_data = {
            'Winning\nTrades': wl_stats.get('winning_trades', 0),
            'Losing\nTrades': wl_stats.get('losing_trades', 0)
        }
        axes[0, 1].bar(win_loss_data.keys(), win_loss_data.values(),
                      color=['green', 'red'], edgecolor='black')
        axes[0, 1].set_ylabel('Number of Trades', fontweight='bold')
        axes[0, 1].set_title(f"Win/Loss Distribution (Win Rate: {wl_stats.get('win_rate', 0):.1f}%)", 
                           fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Average Win vs Loss
        avg_data = {
            'Avg Win': wl_stats.get('avg_win', 0),
            'Avg Loss': abs(wl_stats.get('avg_loss', 0))
        }
        axes[1, 0].bar(avg_data.keys(), avg_data.values(),
                      color=['green', 'red'], edgecolor='black')
        axes[1, 0].set_ylabel('USD', fontweight='bold')
        axes[1, 0].set_title(f"Average Win vs Loss (W/L Ratio: {wl_stats.get('win_loss_ratio', 0):.2f})",
                           fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Value at Risk
        var_data = {
            'VaR 90%': risk_metrics.get('var_90', 0),
            'VaR 95%': risk_metrics.get('var_95', 0),
            'VaR 99%': risk_metrics.get('var_99', 0)
        }
        axes[1, 1].bar(var_data.keys(), [abs(v) for v in var_data.values()],
                      color='darkred', edgecolor='black')
        axes[1, 1].set_ylabel('Loss Threshold', fontweight='bold')
        axes[1, 1].set_title('Value at Risk (VaR)', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
            print(f"✓ Saved risk metrics to {save_path}")
        
        self.figures['risk_metrics'] = fig
        return fig
    
    def plot_backtest_results(self, backtest_results: Dict, save_path: str = None):
        """Plot backtesting results."""
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        # 1. Portfolio value over time for all strategies
        for strategy_name, strategy_df in backtest_results.items():
            if 'net_portfolio_value' in strategy_df.columns:
                axes[0, 0].plot(strategy_df['date'], strategy_df['net_portfolio_value'],
                              label=strategy_name, linewidth=2, alpha=0.7)
        
        axes[0, 0].set_xlabel('Date', fontweight='bold')
        axes[0, 0].set_ylabel('Portfolio Value (USD)', fontweight='bold')
        axes[0, 0].set_title('Strategy Performance Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Final returns comparison
        final_returns = {}
        for strategy_name, strategy_df in backtest_results.items():
            if 'net_portfolio_value' in strategy_df.columns:
                initial = strategy_df['net_portfolio_value'].iloc[0]
                final = strategy_df['net_portfolio_value'].iloc[-1]
                final_returns[strategy_name] = ((final / initial) - 1) * 100
        
        colors_returns = ['green' if v > 0 else 'red' for v in final_returns.values()]
        axes[0, 1].barh(list(final_returns.keys()), list(final_returns.values()),
                       color=colors_returns, edgecolor='black')
        axes[0, 1].set_xlabel('Total Return (%)', fontweight='bold')
        axes[0, 1].set_title('Final Returns by Strategy', fontsize=14, fontweight='bold')
        axes[0, 1].axvline(x=0, color='black', linestyle='--', linewidth=1)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Drawdown comparison (contrarian strategy example)
        if 'contrarian' in backtest_results:
            df = backtest_results['contrarian']
            if 'net_portfolio_value' in df.columns:
                cumulative = df['net_portfolio_value']
                running_max = cumulative.cummax()
                drawdown = ((cumulative - running_max) / running_max) * 100
                
                axes[1, 0].fill_between(df['date'], drawdown, 0, color='red', alpha=0.3)
                axes[1, 0].plot(df['date'], drawdown, color='darkred', linewidth=1)
                axes[1, 0].set_xlabel('Date', fontweight='bold')
                axes[1, 0].set_ylabel('Drawdown (%)', fontweight='bold')
                axes[1, 0].set_title('Drawdown Analysis (Contrarian Strategy)', fontsize=14, fontweight='bold')
                axes[1, 0].tick_params(axis='x', rotation=45)
                axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Trading activity
        trade_counts = {}
        for strategy_name, strategy_df in backtest_results.items():
            if 'trades' in strategy_df.columns:
                trade_counts[strategy_name] = strategy_df['trades'].sum()
        
        if trade_counts:
            axes[1, 1].bar(trade_counts.keys(), trade_counts.values(),
                          color='steelblue', edgecolor='black')
            axes[1, 1].set_ylabel('Number of Trades', fontweight='bold')
            axes[1, 1].set_title('Trading Activity by Strategy', fontsize=14, fontweight='bold')
            axes[1, 1].tick_params(axis='x', rotation=45)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
            print(f"✓ Saved backtest results to {save_path}")
        
        self.figures['backtest_results'] = fig
        return fig
    
    def plot_ml_results(self, ml_metrics: Dict, feature_importance: Dict, save_path: str = None):
        """Plot machine learning results."""
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        # 1. Model comparison - R² scores
        test_r2 = {name: metrics.get('test_r2', 0) for name, metrics in ml_metrics.items()}
        sorted_models = sorted(test_r2.items(), key=lambda x: x[1], reverse=True)
        model_names, r2_scores = zip(*sorted_models)
        
        colors_r2 = ['green' if v > 0 else 'red' for v in r2_scores]
        axes[0, 0].barh(model_names, r2_scores, color=colors_r2, edgecolor='black')
        axes[0, 0].set_xlabel('R² Score', fontweight='bold')
        axes[0, 0].set_title('Model Performance Comparison (Test R²)', fontsize=14, fontweight='bold')
        axes[0, 0].axvline(x=0, color='black', linestyle='--', linewidth=1)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. RMSE comparison
        test_rmse = {name: metrics.get('test_rmse', 0) for name, metrics in ml_metrics.items()}
        sorted_rmse = sorted(test_rmse.items(), key=lambda x: x[1])
        rmse_names, rmse_values = zip(*sorted_rmse)
        
        axes[0, 1].bar(rmse_names, rmse_values, color='coral', edgecolor='black')
        axes[0, 1].set_ylabel('RMSE', fontweight='bold')
        axes[0, 1].set_title('Model RMSE Comparison (Lower is Better)', fontsize=14, fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Feature importance (best model)
        if feature_importance:
            best_model = max(test_r2, key=test_r2.get)
            if best_model in feature_importance:
                importances = feature_importance[best_model]
                sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]
                feat_names, feat_imp = zip(*sorted_features)
                
                axes[1, 0].barh(feat_names, feat_imp, color='teal', edgecolor='black')
                axes[1, 0].set_xlabel('Importance', fontweight='bold')
                axes[1, 0].set_title(f'Top 15 Features ({best_model})', fontsize=14, fontweight='bold')
                axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Train vs Test performance
        train_test_data = []
        for name, metrics in ml_metrics.items():
            train_test_data.append({
                'Model': name,
                'Train R²': metrics.get('train_r2', 0),
                'Test R²': metrics.get('test_r2', 0)
            })
        
        if train_test_data:
            df_tt = pd.DataFrame(train_test_data)
            x = np.arange(len(df_tt))
            width = 0.35
            
            axes[1, 1].bar(x - width/2, df_tt['Train R²'], width, label='Train', 
                          color='lightblue', edgecolor='black')
            axes[1, 1].bar(x + width/2, df_tt['Test R²'], width, label='Test',
                          color='darkblue', edgecolor='black')
            axes[1, 1].set_ylabel('R² Score', fontweight='bold')
            axes[1, 1].set_title('Train vs Test Performance', fontsize=14, fontweight='bold')
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels(df_tt['Model'], rotation=45, ha='right')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
            print(f"✓ Saved ML results to {save_path}")
        
        self.figures['ml_results'] = fig
        return fig
    
    def create_interactive_dashboard(self, daily_stats: pd.DataFrame, save_path: str = None):
        """Create interactive Plotly dashboard."""
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Sentiment Over Time', 'Cumulative PnL',
                          'Daily PnL', 'Win Rate',
                          'Trading Volume', 'Sentiment vs PnL'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"type": "scatter"}]]
        )
        
        # 1. Sentiment over time
        fig.add_trace(
            go.Scatter(x=daily_stats['date'], y=daily_stats['sentiment_value'],
                      mode='lines', name='Sentiment', line=dict(color='blue')),
            row=1, col=1
        )
        
        # 2. Cumulative PnL
        fig.add_trace(
            go.Scatter(x=daily_stats['date'], y=daily_stats['cumulative_pnl'],
                      mode='lines', name='Cumulative PnL', line=dict(color='green')),
            row=1, col=2
        )
        
        # 3. Daily PnL
        colors_pnl = ['green' if x > 0 else 'red' for x in daily_stats['total_pnl']]
        fig.add_trace(
            go.Bar(x=daily_stats['date'], y=daily_stats['total_pnl'],
                  name='Daily PnL', marker_color=colors_pnl),
            row=2, col=1
        )
        
        # 4. Win Rate
        fig.add_trace(
            go.Scatter(x=daily_stats['date'], y=daily_stats['win_rate'],
                      mode='lines+markers', name='Win Rate', line=dict(color='purple')),
            row=2, col=2
        )
        
        # 5. Trading Volume
        fig.add_trace(
            go.Bar(x=daily_stats['date'], y=daily_stats['total_volume'],
                  name='Volume', marker_color='orange'),
            row=3, col=1
        )
        
        # 6. Sentiment vs PnL
        fig.add_trace(
            go.Scatter(x=daily_stats['sentiment_value'], y=daily_stats['total_pnl'],
                      mode='markers', name='Sentiment vs PnL',
                      marker=dict(color=daily_stats['sentiment_value'], colorscale='RdYlGn',
                                showscale=True)),
            row=3, col=2
        )
        
        fig.update_layout(height=1200, showlegend=True, 
                         title_text="Interactive Trading Dashboard",
                         title_font_size=20)
        
        if save_path:
            fig.write_html(save_path)
            print(f"✓ Saved interactive dashboard to {save_path}")
        
        return fig


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    viz = Visualizer()
    viz.plot_sentiment_distribution(data['sentiment'], f"{config.OUTPUT_DIR}/sentiment_dist.png")
    viz.plot_performance_by_sentiment(data['daily_stats'], f"{config.OUTPUT_DIR}/performance.png")
    viz.create_interactive_dashboard(data['daily_stats'], f"{config.OUTPUT_DIR}/dashboard.html")
