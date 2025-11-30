# ⚡ CARA MENJALANKAN PROJECT

## 🎯 SOLUSI CEPAT

### Untuk PowerShell (RECOMMENDED):
```powershell
.\quick_start.ps1
```

### Untuk Command Prompt/Batch:
```cmd
.\quick_start.bat
```

---

## 📝 Atau Manual Step-by-Step

### Jika ada Virtual Environment (.venv):
```powershell
# 1. Preprocessing
& ".\.venv\Scripts\python.exe" src\preprocessing.py

# 2. Training (10-20 menit)
& ".\.venv\Scripts\python.exe" src\training.py

# 3. Prediction
& ".\.venv\Scripts\python.exe" src\prediction.py

# 4. Dashboard
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

### Jika menggunakan System Python:
```powershell
# 1. Preprocessing
python src\preprocessing.py

# 2. Training (10-20 menit)
python src\training.py

# 3. Prediction
python src\prediction.py

# 4. Dashboard
python -m streamlit run app.py
```

---

## 🚨 TROUBLESHOOTING

### Error: "Module not found"
```powershell
python -m pip install -r requirements.txt
```

### Error: "quick_start.bat not recognized"
```powershell
# Gunakan .\ di depan
.\quick_start.bat

# Atau gunakan PowerShell script
.\quick_start.ps1
```

### Error: Execution policy (PowerShell)
```powershell
# Temporary allow
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Then run
.\quick_start.ps1
```

### Dashboard tidak buka otomatis
Buka browser manual ke: **http://localhost:8501**

---

## ⏱️ WAKTU EKSEKUSI

- **Preprocessing**: 2-5 menit
- **Training**: 10-20 menit ⏳ (SABAR YA!)
- **Prediction**: 1-2 menit
- **Dashboard**: Instant ⚡

**Total**: ~15-30 menit

---

## ✅ CURRENT STATUS

Pipeline sedang berjalan! Progress:
- ✅ Preprocessing: DONE
- 🔄 Training: IN PROGRESS (5/7 models trained)
- ⏳ Prediction: Waiting
- ⏳ Dashboard: Waiting

**Tunggu sampai selesai, lalu jalankan dashboard!**

---

## 🎯 SETELAH SELESAI

Check hasil di:
- `models/model_results.csv` → Performa semua model
- `outputs/submission_latest.csv` → Predictions
- Dashboard → Visual interface

Jalankan dashboard:
```powershell
python -m streamlit run app.py
```

Atau dengan virtual environment:
```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

---

## 💡 TIPS

1. **Jangan close terminal** saat training!
2. **Training itu lama** (normal 10-20 menit)
3. **Gunakan PowerShell** untuk hasil terbaik
4. **Check CPU usage** - should be high during training
5. **Be patient** - quality takes time! 🎯

---

**GOOD LUCK!** 🚀
