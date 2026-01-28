"""
MAIN EXECUTION SCRIPT
Bitcoin Market Sentiment vs Trader Performance Analysis
Institutional-Grade Quantitative Research

This script orchestrates the complete analysis pipeline.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import DataPreprocessor
from statistical_analysis import StatisticalAnalyzer
from ml_models import MLPredictor
from risk_analysis import RiskAnalyzer
from strategy_backtesting import StrategyBacktester
from visualization import Visualizer
import config

import json


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "="*100)
    print(text.center(100))
    print("="*100)


def save_summary_report(data: dict, stats: dict, ml_results: dict, 
                       risk_metrics: dict, backtest: dict, output_path: str):
    """Save comprehensive summary report."""
    
    report = []
    report.append("="*100)
    report.append("BITCOIN MARKET SENTIMENT vs TRADER PERFORMANCE ANALYSIS")
    report.append("Institutional-Grade Quantitative Research Report")
    report.append("="*100)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n\n" + "="*100)
    report.append("EXECUTIVE SUMMARY")
    report.append("="*100)
    
    # Data summary
    daily_stats = data['daily_stats']
    report.append(f"\nAnalysis Period: {daily_stats['date'].min()} to {daily_stats['date'].max()}")
    report.append(f"Total Trading Days: {len(daily_stats)}")
    report.append(f"Total Trades Analyzed: {data['merged']['Account'].count():,}")
    report.append(f"Unique Traders: {data['merged']['Account'].nunique():,}")
    report.append(f"Total Trading Volume: ${data['merged']['Size USD'].sum():,.2f}")
    report.append(f"Total PnL: ${data['merged']['Closed PnL'].sum():,.2f}")
    
    # Sentiment distribution
    report.append("\n\nSentiment Distribution:")
    for sentiment, count in data['sentiment']['classification'].value_counts().items():
        pct = (count / len(data['sentiment'])) * 100
        report.append(f"  {sentiment}: {count} days ({pct:.1f}%)")
    
    # Statistical findings
    report.append("\n\n" + "="*100)
    report.append("KEY STATISTICAL FINDINGS")
    report.append("="*100)
    
    if 'correlation' in stats:
        report.append("\nCorrelation Analysis:")
        for key, val in list(stats['correlation'].items())[:5]:
            report.append(f"  {key}:")
            report.append(f"    Pearson r = {val['pearson_r']:.4f} (p = {val['pearson_p']:.4f})")
            report.append(f"    Strength: {val['strength']}")
    
    if 'regime_analysis' in stats:
        report.append("\n\nSentiment Regime Performance:")
        for regime, metrics in stats['regime_analysis'].items():
            if isinstance(metrics, dict) and 'total_pnl' in metrics:
                report.append(f"\n  {regime}:")
                report.append(f"    Total PnL: ${metrics['total_pnl']:,.2f}")
                report.append(f"    Average Daily PnL: ${metrics['avg_daily_pnl']:,.2f}")
                report.append(f"    Win Rate: {metrics['win_rate']:.2f}%")
                report.append(f"    Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
    
    # Risk metrics
    report.append("\n\n" + "="*100)
    report.append("RISK & PERFORMANCE METRICS")
    report.append("="*100)
    
    report.append(f"\nSharpe Ratio: {risk_metrics['sharpe_ratio']:.4f}")
    report.append(f"Sortino Ratio: {risk_metrics['sortino_ratio']:.4f}")
    report.append(f"Calmar Ratio: {risk_metrics['calmar_ratio']:.4f}")
    report.append(f"Max Drawdown: ${risk_metrics['max_drawdown']['max_drawdown']:,.2f}")
    report.append(f"Profit Factor: {risk_metrics['profit_factor']:.2f}")
    
    wl = risk_metrics['win_loss_stats']
    report.append(f"\nWin Rate: {wl['win_rate']:.2f}%")
    report.append(f"Average Win: ${wl['avg_win']:,.2f}")
    report.append(f"Average Loss: ${wl['avg_loss']:,.2f}")
    report.append(f"Win/Loss Ratio: {wl['win_loss_ratio']:.2f}")
    
    # ML Results
    report.append("\n\n" + "="*100)
    report.append("MACHINE LEARNING PREDICTIONS")
    report.append("="*100)
    
    report.append(f"\nBest Model: {ml_results['best_model']}")
    best_metrics = ml_results['metrics'][ml_results['best_model']]
    report.append(f"Test R²: {best_metrics['test_r2']:.4f}")
    report.append(f"Test RMSE: ${best_metrics['test_rmse']:,.2f}")
    report.append(f"Test MAE: ${best_metrics['test_mae']:,.2f}")
    
    report.append("\n\nAll Models Performance:")
    for model_name, metrics in ml_results['metrics'].items():
        report.append(f"  {model_name}: R² = {metrics['test_r2']:.4f}, RMSE = ${metrics['test_rmse']:,.2f}")
    
    # Backtesting
    report.append("\n\n" + "="*100)
    report.append("STRATEGY BACKTESTING RESULTS")
    report.append("="*100)
    
    comparison_df = backtest['comparison']
    report.append(f"\nInitial Capital: ${config.INITIAL_CAPITAL:,.2f}")
    report.append("\nStrategy Performance Ranking:")
    
    for idx, row in comparison_df.iterrows():
        report.append(f"\n{idx + 1}. {row['strategy']}")
        report.append(f"   Total Return: {row['total_return_pct']:.2f}%")
        report.append(f"   Final Value: ${row['final_value']:,.2f}")
        report.append(f"   Sharpe Ratio: {row['sharpe_ratio']:.2f}")
        report.append(f"   Max Drawdown: {row['max_drawdown_pct']:.2f}%")
        report.append(f"   Total Trades: {row['total_trades']:.0f}")
    
    # Recommendations
    report.append("\n\n" + "="*100)
    report.append("STRATEGIC RECOMMENDATIONS")
    report.append("="*100)
    
    best_strategy = comparison_df.iloc[0]
    report.append(f"\n1. OPTIMAL STRATEGY: {best_strategy['strategy']}")
    report.append(f"   - Delivers {best_strategy['total_return_pct']:.2f}% return")
    report.append(f"   - Risk-adjusted performance (Sharpe): {best_strategy['sharpe_ratio']:.2f}")
    
    # Find best sentiment regime
    if 'regime_analysis' in stats:
        regime_pnls = {k: v.get('total_pnl', 0) for k, v in stats['regime_analysis'].items() 
                      if isinstance(v, dict) and 'total_pnl' in v}
        if regime_pnls:
            best_regime = max(regime_pnls, key=regime_pnls.get)
            report.append(f"\n2. BEST SENTIMENT REGIME: {best_regime}")
            report.append(f"   - Total PnL: ${regime_pnls[best_regime]:,.2f}")
            report.append(f"   - Consider overweighting positions in this regime")
    
    report.append(f"\n3. RISK MANAGEMENT:")
    report.append(f"   - Current Max Drawdown: {risk_metrics['max_drawdown']['max_drawdown_pct']:.2f}%")
    report.append(f"   - Recommended Position Sizing (Kelly): {risk_metrics['kelly_criterion']:.2%}")
    report.append(f"   - Value at Risk (95%): {risk_metrics['var_95']:.4f}")
    
    report.append("\n\n" + "="*100)
    report.append("END OF REPORT")
    report.append("="*100)
    
    # Save report
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"\n✓ Comprehensive report saved to {output_path}")
    
    return '\n'.join(report)


def main():
    """Main execution pipeline."""
    
    print_header("INSTITUTIONAL-GRADE QUANTITATIVE ANALYSIS")
    print_header("Bitcoin Market Sentiment vs Trader Performance")
    print(f"\nStarting analysis at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Configuration: {config.REPORT_TITLE}")
    
    # ============================================================================
    # STEP 1: DATA PREPROCESSING
    # ============================================================================
    print_header("STEP 1: DATA PREPROCESSING")
    
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    print("\n✓ Data preprocessing complete")
    print(f"  - Sentiment records: {len(data['sentiment'])}")
    print(f"  - Trading records: {len(data['trading'])}")
    print(f"  - Merged records: {len(data['merged'])}")
    print(f"  - Unique traders: {data['merged']['Account'].nunique()}")
    
    # ============================================================================
    # STEP 2: STATISTICAL ANALYSIS
    # ============================================================================
    print_header("STEP 2: STATISTICAL ANALYSIS")
    
    stat_analyzer = StatisticalAnalyzer(data['daily_stats'], data['merged'])
    statistical_results = stat_analyzer.run_all_tests()
    stat_analyzer.export_results(f"{config.OUTPUT_DIR}/statistical_analysis_results.json")
    
    print("\n✓ Statistical analysis complete")
    
    # ============================================================================
    # STEP 3: MACHINE LEARNING MODELS
    # ============================================================================
    print_header("STEP 3: MACHINE LEARNING PREDICTIONS")
    
    ml_predictor = MLPredictor(data['daily_stats'])
    ml_results = ml_predictor.train_all_models(target_col='total_pnl')
    
    print("\n✓ Machine learning training complete")
    
    # ============================================================================
    # STEP 4: RISK ANALYSIS
    # ============================================================================
    print_header("STEP 4: RISK ANALYSIS")
    
    risk_analyzer = RiskAnalyzer(data['daily_stats'], data['merged'])
    risk_metrics = risk_analyzer.calculate_all_metrics()
    
    print("\n✓ Risk analysis complete")
    print(risk_analyzer.generate_risk_report())
    
    # ============================================================================
    # STEP 5: STRATEGY BACKTESTING
    # ============================================================================
    print_header("STEP 5: STRATEGY BACKTESTING")
    
    backtester = StrategyBacktester(data['daily_stats'], initial_capital=config.INITIAL_CAPITAL)
    backtest_results = backtester.run_all_strategies()
    backtester.export_results(f"{config.OUTPUT_DIR}/backtest_comparison.csv")
    
    print("\n✓ Backtesting complete")
    
    # ============================================================================
    # STEP 6: VISUALIZATION
    # ============================================================================
    print_header("STEP 6: GENERATING VISUALIZATIONS")
    
    visualizer = Visualizer()
    
    # Generate all visualizations
    visualizer.plot_sentiment_distribution(
        data['sentiment'], 
        f"{config.OUTPUT_DIR}/01_sentiment_distribution.png"
    )
    
    visualizer.plot_performance_by_sentiment(
        data['daily_stats'],
        f"{config.OUTPUT_DIR}/02_performance_by_sentiment.png"
    )
    
    visualizer.plot_risk_metrics(
        risk_metrics,
        f"{config.OUTPUT_DIR}/03_risk_metrics.png"
    )
    
    visualizer.plot_backtest_results(
        backtest_results['results'],
        f"{config.OUTPUT_DIR}/04_backtest_results.png"
    )
    
    visualizer.plot_ml_results(
        ml_results['metrics'],
        ml_results['feature_importance'],
        f"{config.OUTPUT_DIR}/05_ml_results.png"
    )
    
    # Interactive dashboard
    visualizer.create_interactive_dashboard(
        data['daily_stats'],
        f"{config.OUTPUT_DIR}/interactive_dashboard.html"
    )
    
    print("\n✓ Visualizations complete")
    print(f"  - All charts saved to {config.OUTPUT_DIR}/")
    
    # ============================================================================
    # STEP 7: GENERATE COMPREHENSIVE REPORT
    # ============================================================================
    print_header("STEP 7: GENERATING FINAL REPORT")
    
    report = save_summary_report(
        data=data,
        stats=statistical_results,
        ml_results=ml_results,
        risk_metrics=risk_metrics,
        backtest=backtest_results,
        output_path=f"{config.REPORTS_DIR}/executive_summary.txt"
    )
    
    # ============================================================================
    # COMPLETION
    # ============================================================================
    print_header("ANALYSIS COMPLETE")
    
    print("\n📊 OUTPUTS GENERATED:")
    print(f"   1. Processed Data: {config.OUTPUT_DIR}/")
    print(f"   2. Statistical Results: {config.OUTPUT_DIR}/statistical_analysis_results.json")
    print(f"   3. ML Models: {config.MODELS_DIR}/")
    print(f"   4. Visualizations: {config.OUTPUT_DIR}/*.png")
    print(f"   5. Interactive Dashboard: {config.OUTPUT_DIR}/interactive_dashboard.html")
    print(f"   6. Executive Report: {config.REPORTS_DIR}/executive_summary.txt")
    print(f"   7. Backtest Results: {config.OUTPUT_DIR}/backtest_comparison.csv")
    
    print("\n🎯 KEY INSIGHTS:")
    best_strategy = backtest_results['comparison'].iloc[0]
    print(f"   • Best Trading Strategy: {best_strategy['strategy']}")
    print(f"   • Expected Return: {best_strategy['total_return_pct']:.2f}%")
    print(f"   • Risk-Adjusted Performance (Sharpe): {best_strategy['sharpe_ratio']:.2f}")
    print(f"   • Overall Sharpe Ratio: {risk_metrics['sharpe_ratio']:.4f}")
    print(f"   • Profit Factor: {risk_metrics['profit_factor']:.2f}")
    print(f"   • Best ML Model: {ml_results['best_model']} (R² = {ml_results['metrics'][ml_results['best_model']]['test_r2']:.4f})")
    
    print(f"\n✓ Analysis completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n" + "="*100)
    
    return {
        'data': data,
        'statistics': statistical_results,
        'ml_results': ml_results,
        'risk_metrics': risk_metrics,
        'backtest': backtest_results
    }


if __name__ == "__main__":
    results = main()
