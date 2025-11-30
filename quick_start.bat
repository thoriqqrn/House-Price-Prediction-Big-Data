@echo off
echo ========================================
echo House Price Prediction - Quick Setup
echo ========================================
echo.

echo Checking Python installation...
python --version
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8 or higher.
    pause
    exit /b 1
)
echo.

echo [1/3] Installing dependencies...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo ERROR: Failed to install dependencies!
    pause
    exit /b 1
)
echo Dependencies installed successfully!
echo.

echo [2/3] Running complete pipeline...
echo This may take 15-30 minutes depending on your hardware.
echo Please be patient...
echo.
python run_pipeline.py
if errorlevel 1 (
    echo ERROR: Pipeline failed!
    pause
    exit /b 1
)
echo.

echo [3/3] Launching dashboard...
echo.
echo Dashboard will open in your browser at http://localhost:8501
echo Press Ctrl+C to stop the dashboard
echo.
python -m streamlit run app.py

pause
