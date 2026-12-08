@echo off
REM ============================================================
REM  CBIR Formes - Script de lancement
REM  Verifie l'environnement, demarre le serveur FastAPI et
REM  ouvre l'interface web dans le navigateur.
REM  Double-cliquez simplement sur ce fichier.
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================================
echo   CBIR Formes - Lancement de l'interface web
echo ============================================================
echo.

REM --- Selection de l'interpreteur Python (.venv si disponible) ---
if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  set "PY=python"
)

REM --- Verification des dependances (sinon installation automatique) ---
"%PY%" -c "import fastapi, uvicorn, cv2, numpy, scipy, matplotlib, reportlab" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Dependances manquantes : execution de setup.bat ...
  call setup.bat
  if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
)

REM --- Construction de l'index des images si absent ---
if not exist ".cbir_index.npz" (
  echo [INFO] Index absent : construction de l'index ...
  "%PY%" main.py index --dataset Formes
)

echo [INFO] Demarrage du serveur sur http://127.0.0.1:8000
echo        Ouvrez cette adresse dans le navigateur si elle ne s'ouvre pas seule.
echo        Fermez cette fenetre pour arreter le serveur.
echo.

REM --- Ouverture du navigateur apres 3 s (en parallele du serveur) ---
start "CBIR-browser" /min cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"

REM --- Lancement du serveur (bloquant, la fenetre reste ouverte) ---
"%PY%" -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000

endlocal
