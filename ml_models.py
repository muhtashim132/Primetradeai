"""
Machine Learning Module
Predictive models for PnL and sentiment-based trading strategies.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import config


class MLPredictor:
    """
    Machine learning models for predicting trading performance based on sentiment.
    """
    
    def __init__(self, daily_stats: pd.DataFrame):
        """Initialize with processed daily statistics."""
        self.daily_stats = daily_stats.copy()
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.predictions = {}
        self.metrics = {}
        
    def prepare_features(self, target_col: str = 'total_pnl') -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for modeling."""
        print("\nPreparing features for ML models...")
        
        df = self.daily_stats.copy()
        
        # Select feature columns
        feature_cols = [
            'sentiment_value', 'sentiment_numeric',
            'total_volume', 'num_traders', 'num_trades',
            'buy_ratio', 'avg_pnl', 'win_rate'
        ]
        
        # Add rolling features if available
        rolling_cols = [col for col in df.columns if 'rolling' in col.lower()]
        feature_cols.extend(rolling_cols)
        
        # Add lagged sentiment if available
        sentiment_lag_cols = [col for col in df.columns if 'sentiment_lag' in col.lower() and 'class' not in col.lower()]
        feature_cols.extend(sentiment_lag_cols)
        
        # Filter to available columns
        available_features = [col for col in feature_cols if col in df.columns and col != target_col]
        
        # Drop rows with missing values
        df_clean = df[available_features + [target_col]].dropna()
        
        X = df_clean[available_features]
        y = df_clean[target_col]
        
        print(f"✓ Features prepared: {len(available_features)} features, {len(X)} samples")
        print(f"  Features: {', '.join(available_features[:10])}{'...' if len(available_features) > 10 else ''}")
        
        return X, y, available_features
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = None) -> Tuple:
        """Split data into train and test sets (time-aware)."""
        test_size = test_size or config.TEST_SIZE
        
        # Time-based split (no shuffle for time series)
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        print(f"\n✓ Data split: Train={len(X_train)}, Test={len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple:
        """Scale features using StandardScaler."""
        scaler = StandardScaler()
        
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        self.scalers['standard'] = scaler
        
        return X_train_scaled, X_test_scaled
    
    def train_linear_models(self, X_train, X_test, y_train, y_test) -> Dict:
        """Train linear regression models."""
        print("\n" + "="*80)
        print("TRAINING LINEAR MODELS")
        print("="*80)
        
        models_to_train = {
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0, random_state=config.RANDOM_STATE),
            'Lasso': Lasso(alpha=0.1, random_state=config.RANDOM_STATE),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=config.RANDOM_STATE)
        }
        
        results = {}
        
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # Metrics
            results[name] = {
                'model': model,
                'train_r2': r2_score(y_train, y_train_pred),
                'test_r2': r2_score(y_test, y_test_pred),
                'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
                'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
                'train_mae': mean_absolute_error(y_train, y_train_pred),
                'test_mae': mean_absolute_error(y_test, y_test_pred),
                'y_pred': y_test_pred
            }
            
            print(f"  Train R²: {results[name]['train_r2']:.4f}")
            print(f"  Test R²: {results[name]['test_r2']:.4f}")
            print(f"  Test RMSE: {results[name]['test_rmse']:.2f}")
            
            self.models[name] = model
        
        return results
    
    def train_ensemble_models(self, X_train, X_test, y_train, y_test) -> Dict:
        """Train ensemble models."""
        print("\n" + "="*80)
        print("TRAINING ENSEMBLE MODELS")
        print("="*80)
        
        models_to_train = {
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=config.RANDOM_STATE,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=config.RANDOM_STATE
            )
        }
        
        results = {}
        
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # Metrics
            results[name] = {
                'model': model,
                'train_r2': r2_score(y_train, y_train_pred),
                'test_r2': r2_score(y_test, y_test_pred),
                'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
                'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
                'train_mae': mean_absolute_error(y_train, y_train_pred),
                'test_mae': mean_absolute_error(y_test, y_test_pred),
                'y_pred': y_test_pred,
                'feature_importance': model.feature_importances_
            }
            
            print(f"  Train R²: {results[name]['train_r2']:.4f}")
            print(f"  Test R²: {results[name]['test_r2']:.4f}")
            print(f"  Test RMSE: {results[name]['test_rmse']:.2f}")
            
            self.models[name] = model
            self.feature_importance[name] = dict(zip(X_train.columns, model.feature_importances_))
        
        return results
    
    def train_xgboost(self, X_train, X_test, y_train, y_test) -> Dict:
        """Train XGBoost model."""
        print("\n" + "="*80)
        print("TRAINING XGBOOST")
        print("="*80)
        
        model = xgb.XGBRegressor(**config.XGBOOST_PARAMS)
        
        # Train
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Predict
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        results = {
            'model': model,
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'y_pred': y_test_pred,
            'feature_importance': model.feature_importances_
        }
        
        print(f"\n  Train R²: {results['train_r2']:.4f}")
        print(f"  Test R²: {results['test_r2']:.4f}")
        print(f"  Test RMSE: {results['test_rmse']:.2f}")
        
        self.models['XGBoost'] = model
        self.feature_importance['XGBoost'] = dict(zip(X_train.columns, model.feature_importances_))
        
        return results
    
    def train_lightgbm(self, X_train, X_test, y_train, y_test) -> Dict:
        """Train LightGBM model."""
        print("\n" + "="*80)
        print("TRAINING LIGHTGBM")
        print("="*80)
        
        model = lgb.LGBMRegressor(**config.LIGHTGBM_PARAMS)
        
        # Train
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)]
        )
        
        # Predict
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        results = {
            'model': model,
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'y_pred': y_test_pred,
            'feature_importance': model.feature_importances_
        }
        
        print(f"\n  Train R²: {results['train_r2']:.4f}")
        print(f"  Test R²: {results['test_r2']:.4f}")
        print(f"  Test RMSE: {results['test_rmse']:.2f}")
        
        self.models['LightGBM'] = model
        self.feature_importance['LightGBM'] = dict(zip(X_train.columns, model.feature_importances_))
        
        return results
    
    def train_catboost(self, X_train, X_test, y_train, y_test) -> Dict:
        """Train CatBoost model."""
        print("\n" + "="*80)
        print("TRAINING CATBOOST")
        print("="*80)
        
        model = CatBoostRegressor(**config.CATBOOST_PARAMS)
        
        # Train
        model.fit(
            X_train, y_train,
            eval_set=(X_test, y_test)
        )
        
        # Predict
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        results = {
            'model': model,
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'y_pred': y_test_pred,
            'feature_importance': model.feature_importances_
        }
        
        print(f"\n  Train R²: {results['train_r2']:.4f}")
        print(f"  Test R²: {results['test_r2']:.4f}")
        print(f"  Test RMSE: {results['test_rmse']:.2f}")
        
        self.models['CatBoost'] = model
        self.feature_importance['CatBoost'] = dict(zip(X_train.columns, model.feature_importances_))
        
        return results
    
    def cross_validate_models(self, X, y, cv_folds: int = None) -> Dict:
        """Perform cross-validation on all models."""
        print("\n" + "="*80)
        print("CROSS-VALIDATION")
        print("="*80)
        
        cv_folds = cv_folds or config.CV_FOLDS
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        cv_results = {}
        
        for name, model in self.models.items():
            print(f"\nCross-validating {name}...")
            
            try:
                scores = cross_val_score(
                    model, X, y,
                    cv=tscv,
                    scoring='r2',
                    n_jobs=-1 if name not in ['XGBoost', 'LightGBM', 'CatBoost'] else 1
                )
                
                cv_results[name] = {
                    'scores': scores,
                    'mean_r2': scores.mean(),
                    'std_r2': scores.std()
                }
                
                print(f"  Mean R² = {scores.mean():.4f} (+/- {scores.std():.4f})")
                
            except Exception as e:
                print(f"  Error: {e}")
                cv_results[name] = {'error': str(e)}
        
        return cv_results
    
    def get_best_model(self, metric: str = 'test_r2') -> Tuple[str, any]:
        """Get the best performing model."""
        best_name = None
        best_score = -float('inf')
        
        for name, results in self.metrics.items():
            if metric in results and results[metric] > best_score:
                best_score = results[metric]
                best_name = name
        
        return best_name, self.models.get(best_name)
    
    def save_models(self, directory: str = None):
        """Save trained models to disk."""
        directory = directory or config.MODELS_DIR
        
        for name, model in self.models.items():
            filename = f"{directory}/{name.replace(' ', '_').lower()}_model.pkl"
            joblib.dump(model, filename)
            print(f"✓ Saved {name} to {filename}")
        
        # Save scalers
        for name, scaler in self.scalers.items():
            filename = f"{directory}/{name}_scaler.pkl"
            joblib.dump(scaler, filename)
    
    def train_all_models(self, target_col: str = 'total_pnl') -> Dict:
        """Train all ML models and return results."""
        print("\n" + "="*80)
        print("MACHINE LEARNING PIPELINE")
        print("="*80)
        
        # Prepare data
        X, y, feature_names = self.prepare_features(target_col)
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale features (for linear models)
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Train models
        linear_results = self.train_linear_models(X_train_scaled, X_test_scaled, y_train, y_test)
        ensemble_results = self.train_ensemble_models(X_train, X_test, y_train, y_test)
        xgb_results = self.train_xgboost(X_train, X_test, y_train, y_test)
        lgb_results = self.train_lightgbm(X_train, X_test, y_train, y_test)
        cat_results = self.train_catboost(X_train, X_test, y_train, y_test)
        
        # Store all metrics
        self.metrics.update(linear_results)
        self.metrics.update(ensemble_results)
        self.metrics['XGBoost'] = xgb_results
        self.metrics['LightGBM'] = lgb_results
        self.metrics['CatBoost'] = cat_results
        
        # Cross-validation
        cv_results = self.cross_validate_models(X, y)
        
        # Print summary
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        print(f"\n{'Model':<20} {'Train R²':<12} {'Test R²':<12} {'Test RMSE':<12} {'Test MAE':<12}")
        print("-" * 68)
        
        for name, results in self.metrics.items():
            print(f"{name:<20} {results['train_r2']:<12.4f} {results['test_r2']:<12.4f} "
                  f"{results['test_rmse']:<12.2f} {results['test_mae']:<12.2f}")
        
        # Best model
        best_name, _ = self.get_best_model('test_r2')
        print(f"\n🏆 Best Model: {best_name} (Test R² = {self.metrics[best_name]['test_r2']:.4f})")
        
        # Feature importance
        print("\n" + "="*80)
        print("TOP 10 FEATURE IMPORTANCES (Best Tree Model)")
        print("="*80)
        
        # Get feature importance from best tree model
        for model_name in ['XGBoost', 'LightGBM', 'CatBoost', 'Random Forest']:
            if model_name in self.feature_importance:
                importances = self.feature_importance[model_name]
                sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
                
                print(f"\n{model_name}:")
                for feat, imp in sorted_features:
                    print(f"  {feat:<30} {imp:.4f}")
                break
        
        # Save models
        self.save_models()
        
        print("\n" + "="*80)
        print("MACHINE LEARNING PIPELINE COMPLETE")
        print("="*80)
        
        return {
            'metrics': self.metrics,
            'cv_results': cv_results,
            'feature_importance': self.feature_importance,
            'best_model': best_name
        }


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    data = preprocessor.process_all()
    
    predictor = MLPredictor(data['daily_stats'])
    results = predictor.train_all_models()
