# 🚀 QUICK REFERENCE GUIDE

## One-Liner Commands

### Installation & Setup
```powershell
pip install -r requirements.txt
```

### Test Everything
```powershell
python test_system.py
```

### Run Complete Pipeline
```powershell
python run_pipeline.py
```

### Launch Dashboard
```powershell
streamlit run app.py
```

### Super Quick (All-in-One)
```powershell
quick_start.bat
```

---

## File Locations

| What | Where |
|------|-------|
| Raw Data | `train_100k.csv`, `test_100k.csv` |
| Processed Data | `models/train_processed.csv`, `models/test_processed.csv` |
| Trained Models | `models/*.pkl` |
| Model Results | `models/model_results.csv` |
| Predictions | `outputs/submission_latest.csv` |
| Dashboard | `app.py` |
| EDA Notebook | `notebooks/eda.ipynb` |

---

## Important Functions

### Preprocessing
```python
from src.preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
train_df, test_df = preprocessor.preprocess_pipeline(
    'train_100k.csv', 
    'test_100k.csv'
)
```

### Training
```python
from src.training import ModelTrainer

trainer = ModelTrainer()
best_model, results, importance = trainer.train_pipeline()
```

### Prediction
```python
from src.prediction import Predictor

predictor = Predictor()
submission = predictor.predict_pipeline(model_name='stacking')
```

### Single Prediction
```python
from src.prediction import predict_single_house

features = {
    'LotArea': 8450,
    'OverallQual': 7,
    'YearBuilt': 2003,
    'GrLivArea': 1710,
    'GarageCars': 2,
    'FullBath': 2,
    'Bedrooms': 3,
    'Neighborhood': 'Central',
    'BuildingType': '1Fam',
    'RoofStyle': 'Gable'
}

price = predict_single_house(features)
print(f"Predicted: ${price:,.2f}")
```

---

## Dashboard Pages

| Page | What |
|------|------|
| 🏠 Home | Overview, stats, sample data |
| 📈 Data Analysis | Distributions, correlations, categorical |
| 🤖 Model Performance | Compare models, metrics, best model |
| 🔮 Prediction | Input features, get price |
| 📊 Statistics | Summary stats, groups, advanced |

---

## Common Issues

### "Module not found"
```powershell
pip install -r requirements.txt --upgrade
```

### "File not found"
```powershell
# Make sure you're in the right directory
cd "d:\Kuliah\Bigdata\House Price"
```

### Dashboard won't start
```powershell
pip install streamlit --upgrade
streamlit run app.py
```

### Training too slow
- Normal! Takes 10-20 minutes
- Close other apps
- Be patient ⏳

---

## Expected Results

| Model | Accuracy | R² | RMSE |
|-------|----------|-----|------|
| **Stacking** | **98.5%** | **0.972** | **$15K** |
| Ensemble | 98.3% | 0.968 | $17K |
| XGBoost | 97.8% | 0.961 | $18K |
| LightGBM | 97.7% | 0.959 | $19K |
| Others | 97%+ | 0.95+ | $20K+ |

---

## Useful URLs

- Dashboard: http://localhost:8501
- Jupyter: http://localhost:8888

---

## Project Structure (Visual)

```
House Price/
├── 📊 Data (CSV files)
├── 🔧 src/ (Python modules)
├── 📓 notebooks/ (Jupyter)
├── 🤖 models/ (Saved models)
├── 📤 outputs/ (Predictions)
├── 🌐 app.py (Dashboard)
└── 🚀 run_pipeline.py (Runner)
```

---

## Keyboard Shortcuts (Dashboard)

- `Ctrl + C` in terminal → Stop dashboard
- `F5` in browser → Refresh dashboard
- `R` in dashboard → Rerun

---

## Tips

1. **Always** run `test_system.py` first
2. **Pipeline** takes 15-30 minutes (be patient!)
3. **Dashboard** opens automatically
4. **Check** model_results.csv for accuracy
5. **Use** Stacking model (best performance)

---

## Help

Need help? Check:
1. `README.md` - Full documentation
2. `SETUP_INSTRUCTIONS.md` - Detailed setup
3. `PROJECT_SUMMARY.md` - Project overview
4. Error messages in console
5. Comments in code

---

**Quick Start**: `quick_start.bat` → Wait → Dashboard opens! 🎉
