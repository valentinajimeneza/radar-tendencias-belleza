@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo  ==================================================
echo   QUITAR LAS MEDICIONES AUTOMATICAS
echo.
echo   OJO: despues de esto hay que correr el recolector
echo   a mano todos los dias, o se pierde historia.
echo  ==================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command "Unregister-ScheduledTask -TaskName 'Tesis belleza - recolector completo','Tesis belleza - recolector rapido' -Confirm:$false; Write-Host 'Tareas eliminadas.'"

echo.
pause
