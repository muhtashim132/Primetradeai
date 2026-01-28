"""
Configuration file for Bitcoin Market Sentiment vs Trader Performance Analysis
"""

import os

# ============================================================================
# FILE PATHS
# ============================================================================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SENTIMENT_FILE = os.path.join(DATA_DIR, 'fear_greed_index.csv')
TRADING_FILE = os.path.join(DATA_DIR, 'historical_data.csv')
OUTPUT_DIR = os.path.join(DATA_DIR, 'outputs')
MODELS_DIR = os.path.join(DATA_DIR, 'models')
REPORTS_DIR = os.path.join(DATA_DIR, 'reports')

# Create directories if they don't exist
for directory in [OUTPUT_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================

# Sentiment Categories
SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
SENTIMENT_COLORS = {
    'Extreme Fear': '#8B0000',
    'Fear': '#DC143C',
    'Neutral': '#FFD700',
    'Greed': '#32CD32',
    'Extreme Greed': '#006400'
}

# Trading Analysis
MIN_TRADES_PER_TRADER = 10  # Minimum trades to include trader in analysis
OUTLIER_THRESHOLD = 0.95  # Percentile for outlier removal
MIN_POSITION_SIZE = 10  # Minimum position size in USD

# Statistical Tests
ALPHA = 0.05  # Significance level for hypothesis testing
CONFIDENCE_LEVEL = 0.95

# Machine Learning
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Feature Engineering
LOOKBACK_PERIODS = [1, 3, 7, 14, 30]  # Days for rolling features
SENTIMENT_LAGS = [1, 2, 3, 5, 7]  # Lag periods for sentiment

# Risk Metrics
RISK_FREE_RATE = 0.04  # Annual risk-free rate (4%)
TRADING_DAYS_PER_YEAR = 365
CONFIDENCE_INTERVALS = [0.90, 0.95, 0.99]

# Visualization
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'
DEFAULT_FIGSIZE = (16, 10)

# Backtesting
INITIAL_CAPITAL = 10000  # USD
TRANSACTION_COST = 0.001  # 0.1% per trade
SLIPPAGE = 0.0005  # 0.05% slippage

# Model Parameters
XGBOOST_PARAMS = {
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'objective': 'reg:squarederror',
    'random_state': RANDOM_STATE
}

LIGHTGBM_PARAMS = {
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'random_state': RANDOM_STATE,
    'verbose': -1
}

CATBOOST_PARAMS = {
    'depth': 6,
    'learning_rate': 0.1,
    'iterations': 100,
    'random_state': RANDOM_STATE,
    'verbose': False
}

# ============================================================================
# REPORT SETTINGS
# ============================================================================
REPORT_TITLE = "Bitcoin Market Sentiment vs Trader Performance Analysis"
REPORT_SUBTITLE = "Institutional-Grade Quantitative Research Report"
ORGANIZATION = "Quantitative Trading Research"
