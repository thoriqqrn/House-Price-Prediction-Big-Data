# 📊 CARA MENJALANKAN EDA (EXPLORATORY DATA ANALYSIS)

## 🎯 2 CARA - PILIH YANG PALING MUDAH!

---

## ✅ CARA 1: PYTHON SCRIPT (PALING MUDAH & PASTI JALAN!)

Gunakan script yang sudah saya buatkan:

```powershell
# Dengan virtual environment
& ".\.venv\Scripts\python.exe" eda_script.py

# Atau dengan system Python
python eda_script.py
```

**Keuntungan:**
- ✅ Pasti jalan tanpa masalah
- ✅ Otomatis save semua plot ke folder `outputs/`
- ✅ Cepat (1-2 menit)
- ✅ Tidak perlu Jupyter

**Output:**
- 6 PNG files di folder `outputs/`:
  * `price_distribution.png`
  * `correlation_matrix.png`
  * `feature_relationships.png`
  * `neighborhood_analysis.png`
  * `outlier_detection.png`
  * `feature_distributions.png`

---

## 📓 CARA 2: JUPYTER NOTEBOOK (INTERACTIVE)

### Step 1: Install Jupyter (kalau belum)
```powershell
python -m pip install jupyter ipykernel
```

### Step 2: Start Jupyter
```powershell
# Dari folder project
jupyter notebook notebooks/eda.ipynb
```

### Step 3: Di Jupyter Notebook
1. **Select Kernel**: Pilih Python kernel yang ada
2. **Run All**: Klik `Cell` → `Run All`
3. Atau run satu-satu: Tekan `Shift + Enter` di tiap cell

### Jika Kernel Error:
```powershell
# Install kernel dulu
python -m ipykernel install --user --name house-price --display-name "Python (House Price)"

# Lalu di Jupyter, pilih kernel "Python (House Price)"
```

---

## 🔧 TROUBLESHOOTING

### Error: "Kernel not found" di VSCode
1. Buka Command Palette (Ctrl+Shift+P)
2. Ketik: "Python: Select Interpreter"
3. Pilih Python dari `.venv`
4. Restart VSCode

### Error: "matplotlib style not found"
Sudah saya fix! File notebook sudah diupdate.

### Notebook cells tidak bisa run
**Solusi terbaik: Pakai Python script aja!**
```powershell
python eda_script.py
```

---

## ⚡ REKOMENDASI SAYA

**Pakai PYTHON SCRIPT** (`eda_script.py`)!

Kenapa?
- ✅ Lebih stabil
- ✅ Lebih cepat
- ✅ Auto-save plots
- ✅ Tidak tergantung Jupyter
- ✅ Langsung dapat hasil

Jalankan:
```powershell
python eda_script.py
```

Done! Cek folder `outputs/` untuk lihat semua visualisasi.

---

## 📁 OUTPUT YANG DIHASILKAN

Setelah run script/notebook, kamu akan dapat:

1. **Console Output:**
   - Summary statistics
   - Correlation values
   - Missing values check
   - Key insights

2. **Plot Files** (di folder `outputs/`):
   - Distribution analysis
   - Correlation heatmap
   - Feature relationships
   - Categorical analysis
   - Outlier detection
   - Feature distributions

---

## 💡 TIPS

### Untuk Presentasi:
1. Run `eda_script.py` dulu
2. Buka semua PNG files dari folder `outputs/`
3. Masukkan ke PowerPoint
4. Tambah penjelasan dari console output

### Untuk Understanding:
1. Baca console output dengan teliti
2. Lihat correlation values
3. Perhatikan outliers
4. Check feature importance

---

## 🚀 QUICK START

```powershell
# 1. Pastikan di folder project
cd "D:\Kuliah\Bigdata\House Price"

# 2. Run EDA script
python eda_script.py

# 3. Check results
explorer outputs
```

Selesai! 🎉

---

**KALAU MASIH ERROR, LANJUT KE STEP BERIKUTNYA AJA!**  
EDA itu optional, yang penting training & dashboard jalan! 😊
