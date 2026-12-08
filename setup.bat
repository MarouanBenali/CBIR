@echo off
REM ============================================================
REM  CBIR Formes - Script d'installation (premier lancement)
REM  Cree un environnement virtuel, installe les dependances
REM  Python et construit l'index des images.
REM  A executer une seule fois (ou apres modification des deps).
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================================
echo   CBIR Formes - Installation (premier lancement)
echo ============================================================
echo.

REM --- 1) Verification de Python ---
where python >nul 2>nul
if errorlevel 1 (
  echo [ERREUR] Python introuvable dans le PATH.
  echo Installez Python 3.10+ : https://www.python.org/downloads/
  pause
  exit /b 1
)

REM --- 2) Environnement virtuel .venv ---
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creation de l'environnement virtuel .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo [ERREUR] Echec de la creation de l'environnement virtuel.
    pause
    exit /b 1
  )
) else (
  echo [1/3] Environnement virtuel .venv deja present.
)

set "PY=.venv\Scripts\python.exe"

REM --- 3) Installation des dependances ---
echo [2/3] Installation des dependances Python ...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install opencv-python numpy scipy matplotlib reportlab python-docx fastapi "uvicorn[standard]" python-multipart httpx pytest
if errorlevel 1 (
  echo [ERREUR] Echec de l'installation des dependances.
  pause
  exit /b 1
)

REM --- 4) Construction de l'index des images ---
echo [3/3] Construction de l'index des images (peut prendre une trentaine de secondes) ...
"%PY%" main.py index --dataset Formes --rebuild
if errorlevel 1 (
  echo [ERREUR] Echec de la construction de l'index.
  pause
  exit /b 1
)

echo.
echo ============================================================
echo   Installation terminee avec succes.
echo   Lancez maintenant : run.bat
echo ============================================================
pause
endlocal
