@echo off
cd /d "%~dp0"
echo ==========================================
echo          BrandPulse AI - Setup
echo ==========================================

if not exist ".venv\\Scripts\\python.exe" (
    echo Creating Python virtual environment...
    py -m venv .venv
    if errorlevel 1 (
        echo Could not create environment. Install Python 3.11 or 3.12 and try again.
        pause
        exit /b 1
    )
)

call ".venv\\Scripts\\activate.bat"
echo Installing required packages...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Package installation failed. Check your Python version and internet connection.
    pause
    exit /b 1
)

echo Training sentiment model...
python train_model.py
if errorlevel 1 (
    echo Model training failed.
    pause
    exit /b 1
)

echo Starting BrandPulse AI...
python -m streamlit run app.py
pause
