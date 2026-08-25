@echo off
REM ============================================================
REM  Datalake Face Auth — Environment Setup (Windows)
REM  Run this ONCE before anything else.
REM  Double-click or run in Anaconda Prompt:
REM    setup_env.bat
REM ============================================================

echo.
echo ============================================================
echo   Datalake Face Auth - Environment Setup
echo   CUDA 13.3 / Python 3.12 / RTX 3060
echo ============================================================
echo.

REM Create conda environment
echo [1/5] Creating conda environment "faceauth"...
call conda create -n faceauth python=3.12 -y
if errorlevel 1 goto error

REM Activate it
echo.
echo [2/5] Activating environment...
call conda activate faceauth
if errorlevel 1 goto error

REM Install PyTorch first (separately — important)
echo.
echo [3/5] Installing PyTorch 2.5.1 with CUDA 12.4 support...
echo       (This is ~2.5GB, may take 10-20 minutes on first run)
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto error

REM Force install facenet-pytorch to bypass legacy dependencies
echo.
echo [4/5] Force-installing facenet-pytorch...
pip install facenet-pytorch==2.6.0 --no-deps
if errorlevel 1 goto error

REM Install remaining dependencies
echo.
echo [5/5] Installing remaining dependencies...
pip install -r ml\requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto error

echo.
echo ============================================================
echo   Setup complete!
echo.
echo   Next steps:
echo     1. conda activate faceauth
echo     2. python setup_check.py        (verify GPU is detected)
echo     3. python download_datasets.py  (downloads all datasets)
echo     4. cd ml
echo     5. python training\face_recognition\distill.py
echo     6. python optimization\export_tflite.py --model all
echo ============================================================
echo.
pause
goto end

:error
echo.
echo ERROR: Something went wrong. Check the output above.
echo Make sure Anaconda/Miniconda is installed and in