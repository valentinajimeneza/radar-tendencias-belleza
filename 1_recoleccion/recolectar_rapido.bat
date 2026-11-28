@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo  ==================================================
echo   RECOLECTOR - pasada rapida
echo   Correr VARIAS VECES AL DIA si se puede
echo.
echo   Busca las subidas nuevas de los canales seguidos,
echo   re-observa los videos con menos de 72 horas y
echo   recoge sus comentarios nuevos. Cuesta poco.
echo  ==================================================
echo.

if not exist ".venv\Scripts\python.exe" (
  echo  ERROR: no se encuentra el entorno .venv  (ver README.md)
  pause
  exit /b 1
)

".venv\Scripts\python.exe" recolector.py --rapido

echo.
pause
