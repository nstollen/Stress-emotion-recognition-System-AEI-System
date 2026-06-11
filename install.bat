@echo off
setlocal
echo ============================================
echo  AEI System - Installation
echo ============================================
echo.
:: Check for Python 3.11
python --version 2>nul | findstr /i "3.11" >nul
if errorlevel 1 (
    py -3.11 --version 2>nul
    if errorlevel 1 (
        echo ERROR: Python 3.11 is not installed or not found.
        echo Please download and install Python 3.11 from:
        echo   https://www.python.org/downloads/release/python-3119/
        echo.
        echo Make sure to check "Add Python to PATH" during installation.
        echo Then re-run this file.
        pause
        exit /b 1
    ) else (
        set PYTHON=py -3.11
    )
) else (
    set PYTHON=python
)
echo [1/5] Python 3.11 found. Creating virtual environment...
%PYTHON% -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)
echo [2/5] Activating virtual environment...
call venv\Scripts\activate.bat
echo [3/5] Installing base packages...
pip install flask transformers==4.47.0 datasets scikit-learn numpy pandas accelerate tokenizers==0.21.0 protobuf
if errorlevel 1 (
    echo ERROR: Failed to install base packages.
    pause
    exit /b 1
)
echo [4/5] Installing CPU-only PyTorch...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo ERROR: Failed to install PyTorch.
    pause
    exit /b 1
)
echo [5/5] Setting up tokenizer vocab files...
python -c "from transformers import BertTokenizer; t = BertTokenizer.from_pretrained('bert-base-uncased'); t.save_pretrained('./saved_models/stress_bert'); t.save_pretrained('./saved_models/emotion_bert'); print('Vocab files saved.')"
if errorlevel 1 (
    echo ERROR: Failed to set up tokenizer files.
    pause
    exit /b 1
)
echo.
echo ============================================
echo  Installation complete!
echo  Run start.bat to launch the app.
echo ============================================
pause