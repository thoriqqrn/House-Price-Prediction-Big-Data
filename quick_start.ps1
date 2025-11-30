# House Price Prediction - PowerShell Quick Start Script

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "House Price Prediction - Quick Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if in correct directory
if (-not (Test-Path "train_100k.csv")) {
    Write-Host "ERROR: train_100k.csv not found!" -ForegroundColor Red
    Write-Host "Please run this script from the project directory." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Check Python installation
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = & python --version 2>&1
    Write-Host "Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "ERROR: Python not found!" -ForegroundColor Red
    Write-Host "Please install Python 3.8 or higher." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host ""

# Check if virtual environment exists
if (Test-Path ".venv") {
    Write-Host "Virtual environment found!" -ForegroundColor Green
    $pythonExe = ".\.venv\Scripts\python.exe"
} else {
    Write-Host "Using system Python..." -ForegroundColor Yellow
    $pythonExe = "python"
}

# Step 1: Install dependencies
Write-Host "[1/3] Installing dependencies..." -ForegroundColor Cyan
try {
    & $pythonExe -m pip install -r requirements.txt --quiet --disable-pip-version-check
    Write-Host "Dependencies installed successfully!" -ForegroundColor Green
} catch {
    Write-Host "ERROR: Failed to install dependencies!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host ""

# Step 2: Run pipeline
Write-Host "[2/3] Running complete pipeline..." -ForegroundColor Cyan
Write-Host "This may take 15-30 minutes depending on your hardware." -ForegroundColor Yellow
Write-Host "Please be patient..." -ForegroundColor Yellow
Write-Host ""

$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

try {
    & $pythonExe run_pipeline.py
    $stopwatch.Stop()
    
    $elapsed = $stopwatch.Elapsed
    Write-Host ""
    Write-Host "Pipeline completed in $($elapsed.Minutes) minutes $($elapsed.Seconds) seconds" -ForegroundColor Green
} catch {
    Write-Host ""
    Write-Host "ERROR: Pipeline failed!" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host ""

# Step 3: Launch dashboard
Write-Host "[3/3] Launching dashboard..." -ForegroundColor Cyan
Write-Host ""
Write-Host "Dashboard will open in your browser at http://localhost:8501" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the dashboard" -ForegroundColor Yellow
Write-Host ""

try {
    & $pythonExe -m streamlit run app.py
} catch {
    Write-Host ""
    Write-Host "Dashboard stopped." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Thank you for using House Price Prediction!" -ForegroundColor Cyan
Read-Host "Press Enter to exit"
