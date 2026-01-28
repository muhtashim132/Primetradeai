# INSTALLATION & SETUP GUIDE

## Quick Installation

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Verify Installation

Run this to check all dependencies:

```python
python -c "import pandas, numpy, sklearn, xgboost, lightgbm, catboost, matplotlib, seaborn, plotly; print('✓ All dependencies installed successfully!')"
```

### Step 3: Run Analysis

**Option A: One-Command Execution**
```bash
python run_analysis.py
```

**Option B: Step-by-Step Execution**
```bash
python main_analysis.py
```

**Option C: Quick Analysis Only**
```bash
python sentiment_trader_analysis.py
```

---

## System Requirements

### Minimum Requirements
- Python 3.8 or higher
- 4 GB RAM
- 1 GB free disk space

### Recommended Requirements
- Python 3.10+
- 8 GB RAM
- 2 GB free disk space
- Multi-core CPU for faster ML training

---

## Data Files Required

Place these files in the same directory as the scripts:

1. **fear_greed_index.csv**
   - Bitcoin Fear & Greed Index data
   - Must contain columns: timestamp, value, classification, date

2. **historical_data.csv**
   - Hyperliquid trading data
   - Must contain columns: Account, Coin, Execution Price, Size USD, Side, Timestamp IST, Closed PnL, Fee

---

## Expected Output Structure

After running the analysis, you'll see:

```
SSS/
├── outputs/
│   ├── merged_data.csv
│   ├── daily_stats.csv
│   ├── trader_stats.csv
│   ├── 01_sentiment_distribution.png
│   ├── 02_performance_by_sentiment.png
│   ├── 03_risk_metrics.png
│   ├── 04_backtest_results.png
│   ├── 05_ml_results.png
│   ├── interactive_dashboard.html
│   ├── backtest_comparison.csv
│   └── statistical_analysis_results.json
│
├── models/
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── catboost_model.pkl
│   └── ... (other models)
│
└── reports/
    └── executive_summary.txt
```

---

## Troubleshooting Common Issues

### Issue 1: ImportError for a package
**Solution:**
```bash
pip install <package_name> --upgrade
```

### Issue 2: "Data file not found"
**Solution:**
- Ensure CSV files are in the same directory as the scripts
- Check file names match exactly: fear_greed_index.csv and historical_data.csv

### Issue 3: Memory Error
**Solution:**
- Close other applications
- Or reduce data size by filtering in config.py

### Issue 4: Slow execution
**Solution:**
- Reduce CV_FOLDS in config.py (from 5 to 3)
- Use fewer ML models (comment out in ml_models.py)

### Issue 5: Visualization issues
**Solution:**
```bash
pip install matplotlib seaborn plotly kaleido --upgrade
```

---

## Running Individual Modules

You can run specific analyses:

### Data Preprocessing Only
```python
from data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
data = preprocessor.process_all()
```

### Statistical Analysis Only
```python
from data_preprocessing import DataPreprocessor
from statistical_analysis import StatisticalAnalyzer

preprocessor = DataPreprocessor()
data = preprocessor.process_all()

analyzer = StatisticalAnalyzer(data['daily_stats'], data['merged'])
results = analyzer.run_all_tests()
```

### ML Training Only
```python
from data_preprocessing import DataPreprocessor
from ml_models import MLPredictor

preprocessor = DataPreprocessor()
data = preprocessor.process_all()

predictor = MLPredictor(data['daily_stats'])
results = predictor.train_all_models()
```

---

## Configuration Options

Edit `config.py` to customize analysis:

```python
# Minimum trades per trader
MIN_TRADES_PER_TRADER = 10

# Statistical significance level
ALPHA = 0.05

# Machine learning test split
TEST_SIZE = 0.2

# Backtesting initial capital
INITIAL_CAPITAL = 10000

# Transaction costs
TRANSACTION_COST = 0.001  # 0.1%
```

---

## Performance Tips

1. **Speed up ML training:**
   - Set `n_jobs=-1` for parallel processing
   - Reduce `CV_FOLDS` to 3

2. **Reduce memory usage:**
   - Increase `MIN_TRADES_PER_TRADER` to filter data
   - Process data in chunks

3. **Focus on specific analyses:**
   - Comment out unwanted modules in main_analysis.py
   - Run individual module scripts directly

---

## Getting Help

1. **Read the README.md** - Comprehensive documentation
2. **Check module docstrings** - Each function is documented
3. **Review example outputs** - outputs/ folder has samples
4. **Examine config.py** - All parameters explained

---

## Next Steps After Installation

1. ✅ Run `python run_analysis.py`
2. ✅ Check `outputs/interactive_dashboard.html`
3. ✅ Read `reports/executive_summary.txt`
4. ✅ Review all visualizations in `outputs/`
5. ✅ Analyze strategy results in `outputs/backtest_comparison.csv`

---

**You're ready to discover insights from Bitcoin sentiment and trader performance!** 🚀
