@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo  ==================================================
echo   PROGRAMAR LAS MEDICIONES AUTOMATICAS
echo.
echo   Deja el recolector corriendo solo:
echo     07:00  completa
echo     13:00  rapida
echo     19:00  rapida
echo     01:00  rapida
echo.
echo   Se hace UNA SOLA VEZ.
echo  ==================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0programar_tareas.ps1"

echo.
pause
