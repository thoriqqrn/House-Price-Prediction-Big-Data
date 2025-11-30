# House Price Prediction - Setup Instructions

## 📋 Prerequisites
- Python 3.8 atau lebih baru
- pip (Python package installer)

## 🚀 Quick Start

### 1. Install Dependencies
Buka PowerShell/Command Prompt di folder project ini, lalu jalankan:

```powershell
pip install -r requirements.txt
```

Tunggu sampai semua package terinstall (mungkin butuh beberapa menit).

### 2. Run Complete Pipeline (Recommended)
Cara paling mudah - jalankan semua proses sekaligus:

```powershell
python run_pipeline.py
```

Script ini akan menjalankan:
- ✅ Data preprocessing
- ✅ Model training (5+ models)
- ✅ Generate predictions

Proses ini akan memakan waktu beberapa menit tergantung spesifikasi komputer.

### 3. Launch Dashboard
Setelah pipeline selesai, jalankan dashboard:

```powershell
streamlit run app.py
```

Browser akan otomatis terbuka ke `http://localhost:8501`

## 📝 Alternative: Run Step by Step

Jika ingin menjalankan secara manual step-by-step:

### Step 1: Preprocessing
```powershell
python src/preprocessing.py
```

### Step 2: Training
```powershell
python src/training.py
```

### Step 3: Prediction
```powershell
python src/prediction.py
```

### Step 4: Dashboard
```powershell
streamlit run app.py
```

## 📊 Optional: Exploratory Data Analysis (EDA)

Untuk melihat analisis data yang lebih detail dengan visualisasi:

```powershell
jupyter notebook notebooks/eda.ipynb
```

*Note: Jika jupyter belum terinstall, install dengan: `pip install jupyter`*

## 🎯 Target Akurasi

Project ini menargetkan akurasi **98%** menggunakan:
- Random Forest
- XGBoost  
- LightGBM
- CatBoost
- Gradient Boosting
- Ensemble Methods (Voting & Stacking)

## 📁 Output Files

Setelah menjalankan pipeline, file-file berikut akan dibuat:

### Folder `models/`
- `train_processed.csv` - Data training yang sudah diproses
- `test_processed.csv` - Data testing yang sudah diproses
- `*.pkl` - Model files (RandomForest, XGBoost, LightGBM, dll)
- `scaler.pkl` - Scaler untuk normalisasi
- `label_encoders.pkl` - Encoders untuk categorical features
- `model_results.csv` - Performa semua model

### Folder `outputs/`
- `submission_latest.csv` - Prediksi terbaru
- `submission_YYYYMMDD_HHMMSS.csv` - Prediksi dengan timestamp

## 🐛 Troubleshooting

### Error: Module not found
```powershell
pip install -r requirements.txt --upgrade
```

### Error: File not found
Pastikan Anda berada di folder yang benar (folder yang ada file `train_100k.csv`)

### Streamlit tidak jalan
```powershell
pip uninstall streamlit
pip install streamlit
```

### Model training lambat
Ini normal! Training 5+ models dengan 80k+ data membutuhkan waktu. 
Specifications minimal: 
- RAM: 8GB+
- CPU: 4 cores+

## 📧 Support

Jika ada masalah atau pertanyaan, bisa cek:
1. Error messages di console
2. File README.md untuk info detail
3. Comments di dalam kode

## ✅ Checklist Sebelum Submit

- [ ] Semua dependencies terinstall
- [ ] Pipeline berjalan tanpa error
- [ ] Akurasi model mencapai target (≥98%)
- [ ] Dashboard bisa diakses dan berfungsi
- [ ] File prediksi ter-generate di folder `outputs/`
- [ ] Dokumentasi lengkap

---

**Good luck dengan project Big Data-nya! 🚀**
