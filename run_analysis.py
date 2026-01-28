"""
QUICK START GUIDE
Execute this file to run the complete analysis in one command.
"""

import os
import sys

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║          BITCOIN MARKET SENTIMENT vs TRADER PERFORMANCE ANALYSIS             ║
║                   Institutional-Grade Quantitative Research                  ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Starting comprehensive analysis...

This will execute:
  1. Data Preprocessing & Feature Engineering
  2. Statistical Analysis (ANOVA, Regression, Correlation)
  3. Machine Learning Model Training (XGBoost, LightGBM, etc.)
  4. Risk Analysis (Sharpe, VaR, Drawdown)
  5. Strategy Backtesting (6+ strategies)
  6. Professional Visualizations
  7. Executive Report Generation

Estimated time: 5-15 minutes
""")

# Check if data files exist
if not os.path.exists('fear_greed_index.csv'):
    print("❌ ERROR: fear_greed_index.csv not found!")
    print("   Please ensure the sentiment data file is in the current directory.")
    sys.exit(1)

if not os.path.exists('historical_data.csv'):
    print("❌ ERROR: historical_data.csv not found!")
    print("   Please ensure the trading data file is in the current directory.")
    sys.exit(1)

print("✓ Data files found\n")

# Import and run main analysis
try:
    print("Importing analysis modules...")
    from main_analysis import main
    
    print("✓ Modules loaded successfully\n")
    print("="*80)
    print("STARTING ANALYSIS PIPELINE")
    print("="*80)
    
    # Run the complete analysis
    results = main()
    
    print("\n\n")
    print("╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║                         ANALYSIS COMPLETED SUCCESSFULLY!                     ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝")
    
    print("\n📁 CHECK YOUR OUTPUTS:")
    print("   • outputs/ - Processed data, charts, and results")
    print("   • models/ - Trained machine learning models")
    print("   • reports/ - Executive summary and detailed reports")
    
    print("\n📊 QUICK INSIGHTS:")
    print(f"   • Best Strategy: {results['backtest']['comparison'].iloc[0]['strategy']}")
    print(f"   • Sharpe Ratio: {results['risk_metrics']['sharpe_ratio']:.2f}")
    print(f"   • Best ML Model: {results['ml_results']['best_model']}")
    
    print("\n✨ Next steps:")
    print("   1. Open outputs/interactive_dashboard.html in your browser")
    print("   2. Review reports/executive_summary.txt for detailed insights")
    print("   3. Check outputs/ folder for all visualizations")
    
    print("\n" + "="*80)
    
except Exception as e:
    print(f"\n❌ ERROR during analysis: {e}")
    print("\nTroubleshooting:")
    print("  1. Ensure all dependencies are installed: pip install -r requirements.txt")
    print("  2. Check that data files are properly formatted")
    print("  3. Verify Python version is 3.8 or higher")
    import traceback
    traceback.print_exc()
    sys.exit(1)
