"""
Data Preprocessing Module
Handles loading, cleaning, and feature engineering for sentiment and trading data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
from typing import Tuple, Dict, List
warnings.filterwarnings('ignore')

import config


class DataPreprocessor:
    """
    Comprehensive data preprocessing for sentiment and trading data.
    """
    
    def __init__(self, sentiment_path: str = None, trading_path: str = None):
        """Initialize with data paths."""
        self.sentiment_path = sentiment_path or config.SENTIMENT_FILE
        self.trading_path = trading_path or config.TRADING_FILE
        self.sentiment_df = None
        self.trading_df = None
        self.merged_df = None
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and perform initial preprocessing of datasets."""
        print("Loading datasets...")
        
        # Load sentiment data
        self.sentiment_df = pd.read_csv(self.sentiment_path)
        self.sentiment_df['date'] = pd.to_datetime(self.sentiment_df['date'])
        self.sentiment_df = self.sentiment_df.sort_values('date')
        
        # Load trading data
        self.trading_df = pd.read_csv(self.trading_path)
        
        # Parse timestamp - handle different formats
        try:
            self.trading_df['datetime'] = pd.to_datetime(
                self.trading_df['Timestamp IST'], 
                format='%d-%m-%Y %H:%M'
            )
        except:
            self.trading_df['datetime'] = pd.to_datetime(self.trading_df['Timestamp IST'])
        
        self.trading_df['date'] = pd.to_datetime(self.trading_df['datetime'].dt.date)
        self.trading_df = self.trading_df.sort_values('datetime')
        
        print(f"✓ Loaded {len(self.sentiment_df)} sentiment records")
        print(f"✓ Loaded {len(self.trading_df)} trading records")
        
        return self.sentiment_df, self.trading_df
    
    def clean_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Clean and validate data."""
        print("\nCleaning data...")
        
        # Clean sentiment data
        initial_sentiment = len(self.sentiment_df)
        self.sentiment_df = self.sentiment_df.dropna(subset=['value', 'classification'])
        self.sentiment_df = self.sentiment_df[
            (self.sentiment_df['value'] >= 0) & 
            (self.sentiment_df['value'] <= 100)
        ]
        print(f"✓ Sentiment: Removed {initial_sentiment - len(self.sentiment_df)} invalid records")
        
        # Clean trading data
        initial_trading = len(self.trading_df)
        
        # Remove rows with missing critical fields
        self.trading_df = self.trading_df.dropna(subset=['Execution Price', 'Size USD', 'Side'])
        
        # Remove invalid trades
        self.trading_df = self.trading_df[self.trading_df['Execution Price'] > 0]
        self.trading_df = self.trading_df[self.trading_df['Size USD'] >= config.MIN_POSITION_SIZE]
        
        # Convert numeric columns
        numeric_cols = ['Execution Price', 'Size Tokens', 'Size USD', 'Closed PnL', 'Fee', 'Start Position']
        for col in numeric_cols:
            if col in self.trading_df.columns:
                self.trading_df[col] = pd.to_numeric(self.trading_df[col], errors='coerce')
        
        # Fill NaN in Closed PnL with 0 (for open positions)
        self.trading_df['Closed PnL'] = self.trading_df['Closed PnL'].fillna(0)
        
        print(f"✓ Trading: Removed {initial_trading - len(self.trading_df)} invalid records")
        
        return self.sentiment_df, self.trading_df
    
    def create_sentiment_features(self) -> pd.DataFrame:
        """Create advanced sentiment features."""
        print("\nEngineering sentiment features...")
        
        df = self.sentiment_df.copy()
        
        # Numerical encoding of sentiment
        sentiment_map = {
            'Extreme Fear': 1,
            'Fear': 2,
            'Neutral': 3,
            'Greed': 4,
            'Extreme Greed': 5
        }
        df['sentiment_numeric'] = df['classification'].map(sentiment_map)
        
        # Rolling features
        for period in config.LOOKBACK_PERIODS:
            df[f'sentiment_ma_{period}d'] = df['value'].rolling(window=period, min_periods=1).mean()
            df[f'sentiment_std_{period}d'] = df['value'].rolling(window=period, min_periods=1).std()
            df[f'sentiment_min_{period}d'] = df['value'].rolling(window=period, min_periods=1).min()
            df[f'sentiment_max_{period}d'] = df['value'].rolling(window=period, min_periods=1).max()
        
        # Momentum features
        df['sentiment_change_1d'] = df['value'].diff(1)
        df['sentiment_change_7d'] = df['value'].diff(7)
        df['sentiment_pct_change_1d'] = df['value'].pct_change(1)
        
        # Volatility
        df['sentiment_volatility_7d'] = df['value'].rolling(window=7).std()
        df['sentiment_volatility_30d'] = df['value'].rolling(window=30).std()
        
        # Regime indicators
        df['is_extreme_fear'] = (df['classification'] == 'Extreme Fear').astype(int)
        df['is_fear'] = (df['classification'] == 'Fear').astype(int)
        df['is_neutral'] = (df['classification'] == 'Neutral').astype(int)
        df['is_greed'] = (df['classification'] == 'Greed').astype(int)
        df['is_extreme_greed'] = (df['classification'] == 'Extreme Greed').astype(int)
        
        # Sentiment zones
        df['sentiment_zone'] = pd.cut(
            df['value'], 
            bins=[0, 25, 45, 55, 75, 100],
            labels=['Extreme Fear Zone', 'Fear Zone', 'Neutral Zone', 'Greed Zone', 'Extreme Greed Zone']
        )
        
        # Days in current sentiment
        df['sentiment_streak'] = (df['classification'] != df['classification'].shift()).cumsum()
        df['days_in_sentiment'] = df.groupby('sentiment_streak').cumcount() + 1
        
        print(f"✓ Created {len([c for c in df.columns if c not in self.sentiment_df.columns])} new sentiment features")
        
        self.sentiment_df = df
        return df
    
    def create_trading_features(self) -> pd.DataFrame:
        """Create trading-specific features."""
        print("\nEngineering trading features...")
        
        df = self.trading_df.copy()
        
        # Trade characteristics
        df['is_buy'] = (df['Side'] == 'BUY').astype(int)
        df['is_sell'] = (df['Side'] == 'SELL').astype(int)
        df['is_profitable'] = (df['Closed PnL'] > 0).astype(int)
        df['is_loss'] = (df['Closed PnL'] < 0).astype(int)
        
        # Time-based features
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Trade size categories
        df['size_category'] = pd.qcut(
            df['Size USD'], 
            q=5, 
            labels=['XS', 'S', 'M', 'L', 'XL'],
            duplicates='drop'
        )
        
        # Position changes
        df['position_change'] = df['Size Tokens'] * df.apply(
            lambda x: 1 if x['Side'] == 'BUY' else -1, axis=1
        )
        
        # Calculate returns (for trades with PnL)
        df['return_pct'] = np.where(
            df['Size USD'] > 0,
            (df['Closed PnL'] / df['Size USD']) * 100,
            0
        )
        
        # Fee ratio
        df['fee_ratio'] = np.where(
            df['Size USD'] > 0,
            (df['Fee'] / df['Size USD']) * 100,
            0
        )
        
        print(f"✓ Created {len([c for c in df.columns if c not in self.trading_df.columns])} new trading features")
        
        self.trading_df = df
        return df
    
    def create_trader_features(self) -> pd.DataFrame:
        """Create trader-level aggregated features."""
        print("\nEngineering trader-level features...")
        
        trader_stats = self.trading_df.groupby('Account').agg({
            'Closed PnL': ['sum', 'mean', 'std', 'count'],
            'Size USD': ['sum', 'mean'],
            'is_profitable': 'mean',
            'is_buy': 'mean',
            'Fee': 'sum'
        }).reset_index()
        
        trader_stats.columns = ['Account', 'total_pnl', 'avg_pnl', 'pnl_volatility', 
                                'total_trades', 'total_volume', 'avg_trade_size',
                                'win_rate', 'buy_ratio', 'total_fees']
        
        # Calculate Sharpe-like ratio
        trader_stats['profit_factor'] = np.where(
            trader_stats['pnl_volatility'] > 0,
            trader_stats['avg_pnl'] / trader_stats['pnl_volatility'],
            0
        )
        
        # Trader classification
        trader_stats['trader_type'] = pd.cut(
            trader_stats['total_trades'],
            bins=[0, 50, 200, 1000, float('inf')],
            labels=['Casual', 'Active', 'Professional', 'Institutional']
        )
        
        # Profitability classification
        trader_stats['profitability_class'] = pd.cut(
            trader_stats['total_pnl'],
            bins=[float('-inf'), -1000, -100, 100, 1000, float('inf')],
            labels=['Heavy Loss', 'Loss', 'Breakeven', 'Profit', 'Heavy Profit']
        )
        
        print(f"✓ Created trader profiles for {len(trader_stats)} unique traders")
        
        return trader_stats
    
    def merge_datasets(self) -> pd.DataFrame:
        """Merge sentiment and trading data."""
        print("\nMerging datasets...")
        
        # Merge on date
        merged = self.trading_df.merge(
            self.sentiment_df,
            on='date',
            how='left',
            suffixes=('', '_sentiment')
        )
        
        # Add lagged sentiment features
        for lag in config.SENTIMENT_LAGS:
            lagged_sentiment = self.sentiment_df[['date', 'value', 'classification']].copy()
            lagged_sentiment['date'] = lagged_sentiment['date'] + timedelta(days=lag)
            lagged_sentiment = lagged_sentiment.rename(columns={
                'value': f'sentiment_lag_{lag}d',
                'classification': f'sentiment_class_lag_{lag}d'
            })
            merged = merged.merge(lagged_sentiment, on='date', how='left')
        
        # Remove records without sentiment data
        initial_len = len(merged)
        merged = merged.dropna(subset=['classification'])
        print(f"✓ Merged dataset: {len(merged)} records ({initial_len - len(merged)} dropped without sentiment)")
        
        self.merged_df = merged
        return merged
    
    def create_daily_aggregates(self) -> pd.DataFrame:
        """Create daily aggregated metrics."""
        print("\nCreating daily aggregates...")
        
        daily = self.merged_df.groupby('date').agg({
            'Closed PnL': ['sum', 'mean', 'std', 'count'],
            'Size USD': 'sum',
            'Account': 'nunique',
            'is_profitable': ['sum', 'mean'],
            'is_buy': 'mean',
            'Fee': 'sum',
            'value': 'first',  # Sentiment value
            'classification': 'first',  # Sentiment classification
            'sentiment_numeric': 'first'
        }).reset_index()
        
        daily.columns = ['date', 'total_pnl', 'avg_pnl', 'pnl_std', 'num_trades',
                        'total_volume', 'num_traders', 'winning_trades', 'win_rate',
                        'buy_ratio', 'total_fees', 'sentiment_value', 
                        'sentiment_class', 'sentiment_numeric']
        
        # Calculate additional metrics
        daily['avg_volume_per_trade'] = daily['total_volume'] / daily['num_trades']
        daily['avg_trades_per_trader'] = daily['num_trades'] / daily['num_traders']
        daily['net_pnl_after_fees'] = daily['total_pnl'] - daily['total_fees']
        
        # Cumulative metrics
        daily = daily.sort_values('date')
        daily['cumulative_pnl'] = daily['total_pnl'].cumsum()
        daily['cumulative_volume'] = daily['total_volume'].cumsum()
        daily['cumulative_trades'] = daily['num_trades'].cumsum()
        
        # Rolling metrics
        for window in [7, 30]:
            daily[f'rolling_pnl_{window}d'] = daily['total_pnl'].rolling(window=window).sum()
            daily[f'rolling_win_rate_{window}d'] = daily['win_rate'].rolling(window=window).mean()
            daily[f'rolling_volume_{window}d'] = daily['total_volume'].rolling(window=window).sum()
        
        print(f"✓ Created daily aggregates for {len(daily)} trading days")
        
        return daily
    
    def process_all(self) -> Dict[str, pd.DataFrame]:
        """Execute full preprocessing pipeline."""
        print("\n" + "="*80)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*80)
        
        # Load data
        self.load_data()
        
        # Clean data
        self.clean_data()
        
        # Feature engineering
        self.create_sentiment_features()
        self.create_trading_features()
        
        # Merge datasets
        merged_df = self.merge_datasets()
        
        # Create aggregates
        trader_stats = self.create_trader_features()
        daily_stats = self.create_daily_aggregates()
        
        print("\n" + "="*80)
        print("PREPROCESSING COMPLETE")
        print("="*80)
        
        return {
            'sentiment': self.sentiment_df,
            'trading': self.trading_df,
            'merged': merged_df,
            'trader_stats': trader_stats,
            'daily_stats': daily_stats
        }
    
    def get_summary_statistics(self) -> Dict:
        """Get summary statistics of processed data."""
        if self.merged_df is None:
            raise ValueError("Data not processed yet. Run process_all() first.")
        
        return {
            'date_range': {
                'start': self.merged_df['date'].min(),
                'end': self.merged_df['date'].max(),
                'days': (self.merged_df['date'].max() - self.merged_df['date'].min()).days
            },
            'trading': {
                'total_trades': len(self.merged_df),
                'total_traders': self.merged_df['Account'].nunique(),
                'total_volume': self.merged_df['Size USD'].sum(),
                'total_pnl': self.merged_df['Closed PnL'].sum(),
                'total_fees': self.merged_df['Fee'].sum()
            },
            'sentiment': {
                'avg_score': self.sentiment_df['value'].mean(),
                'sentiment_distribution': self.sentiment_df['classification'].value_counts().to_dict()
            }
        }


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    print("\n\nSummary Statistics:")
    print(preprocessor.get_summary_statistics())
    
    # Save processed data
    data['merged'].to_csv(config.OUTPUT_DIR + '/merged_data.csv', index=False)
    data['daily_stats'].to_csv(config.OUTPUT_DIR + '/daily_stats.csv', index=False)
    data['trader_stats'].to_csv(config.OUTPUT_DIR + '/trader_stats.csv', index=False)
    
    print(f"\n✓ Processed data saved to {config.OUTPUT_DIR}")
