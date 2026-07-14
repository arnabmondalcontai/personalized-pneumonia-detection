@echo off
echo ==========================================
echo   Federated Meta-Learning Project Setup
echo   Personalized Pneumonia Detection
echo ==========================================
echo.

REM Create virtual environment
echo [1/4] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat
echo   Done.

REM Upgrade pip
pip install --upgrade pip --quiet

REM Install dependencies
echo [2/4] Installing dependencies...
pip install -r requirements.txt --quiet
echo   Done.

REM Create necessary directories
echo [3/4] Creating project directories...
mkdir data 2>nul
mkdir results\experiments 2>nul
mkdir results\partitions 2>nul
mkdir results\checkpoints 2>nul
mkdir results\figures 2>nul
mkdir results\tables 2>nul
mkdir logs 2>nul
echo   Done.

REM Check for dataset
echo [4/4] Checking for dataset...
if exist "data\pneumoniamnist.npz" (
    echo   Dataset found: data\pneumoniamnist.npz
) else (
    echo   Dataset NOT found!
    echo   Please place pneumoniamnist.npz in data\ folder
)

echo.
echo ==========================================
echo   Setup complete!
echo.
echo   Activate environment:
echo     venv\Scripts\activate.bat
echo.
echo   Quick start:
echo     python quickstart.py
echo.
echo   Launch dashboard:
echo     streamlit run dashboard\app.py
echo ==========================================
pause
