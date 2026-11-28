@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo  ==================================================
echo   RECOLECTOR - corrida completa
echo   Correr UNA VEZ AL DIA (idealmente a la misma hora)
echo.
echo   Cohorte + descubrimiento + comentarios.
echo   Cuesta unas 1.500 unidades de las 10.000 diarias.
echo  ==================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo  ERROR: no se encuentra el entorno .venv  (ver README.md)
  pause
  exit /b 1
)

".venv\Scripts\python.exe" recolector.py

echo.
pause
