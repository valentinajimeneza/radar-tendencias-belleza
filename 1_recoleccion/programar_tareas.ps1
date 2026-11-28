# Registra las tareas programadas del recolector en Windows.
#
# Por que hace falta
# -----------------
# Un video de belleza explota en cuestion de horas. Con una sola medicion al dia
# no hay forma de distinguir el que arranca lento y va subiendo (el que interesa)
# del que hace un pico y se muere: la primera observacion caeria en cualquier
# punto entre las 0 y las 24 horas de publicado, sin resolucion intradia.
#
# Con cuatro mediciones al dia cada video queda medido cerca de las 6, 12, 18 y
# 24 horas de nacido, que es la escala en la que ocurre el fenomeno.
#
# Ademas, dejar esto a que alguien se acuerde de darle doble clic cuatro veces al
# dia durante dos meses no es un plan realista.
#
# Que registra
# ------------
#   07:00           corrida completa  (cohorte + descubrimiento + comentarios)
#   13:00 19:00 01:00   pasadas rapidas (subidas nuevas + los videos de menos de 72 h)
#
# Corren con pythonw.exe, que no abre ventana de consola: no interrumpen a nadie.
# La salida queda en datos\log_recolector.txt.
#
# Si el equipo estaba apagado a la hora de una tarea, se ejecuta en cuanto se
# encienda (StartWhenAvailable). Tambien corre con el portatil en bateria.
#
# Uso:  doble clic en programar_tareas.bat
# Para quitarlas: doble clic en quitar_tareas.bat

$ErrorActionPreference = "Stop"

$proy   = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $proy ".venv\Scripts\pythonw.exe"
$script = Join-Path $proy "recolector.py"

if (-not (Test-Path $python)) {
    Write-Host "ERROR: no se encuentra $python" -ForegroundColor Red
    Write-Host "Revisa el entorno .venv (ver README.md)."
    exit 1
}
if (-not (Test-Path $script)) {
    Write-Host "ERROR: no se encuentra $script" -ForegroundColor Red
    exit 1
}

# Ajustes comunes: recuperar la corrida perdida si el equipo estaba apagado,
# funcionar en bateria y no quedarse colgada mas de dos horas.
$ajustes = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -MultipleInstances IgnoreNew

$quien = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

function Registrar($nombre, $argumentos, $disparadores, $descripcion) {
    $accion = New-ScheduledTaskAction -Execute $python -Argument $argumentos -WorkingDirectory $proy
    Register-ScheduledTask -TaskName $nombre -Action $accion -Trigger $disparadores `
        -Settings $ajustes -Principal $quien -Description $descripcion -Force | Out-Null
    Write-Host ("  OK  " + $nombre) -ForegroundColor Green
}

Write-Host ""
Write-Host "Registrando las tareas del recolector..." -ForegroundColor Cyan
Write-Host ""

Registrar "Tesis belleza - recolector completo" `
    ('"' + $script + '" --log') `
    (New-ScheduledTaskTrigger -Daily -At 7:00am) `
    "Corrida completa: cohorte, descubrimiento, observacion y comentarios."

Registrar "Tesis belleza - recolector rapido" `
    ('"' + $script + '" --rapido --log') `
    @(
        (New-ScheduledTaskTrigger -Daily -At 1:00pm),
        (New-ScheduledTaskTrigger -Daily -At 7:00pm),
        (New-ScheduledTaskTrigger -Daily -At 1:00am)
    ) `
    "Pasada rapida: re-observa los videos de menos de 72 horas y sus comentarios nuevos."

Write-Host ""
Write-Host "Listo. Horario:" -ForegroundColor Cyan
Write-Host "   07:00   completa"
Write-Host "   13:00   rapida"
Write-Host "   19:00   rapida"
Write-Host "   01:00   rapida"
Write-Host ""
Write-Host "La salida de cada corrida queda en  datos\log_recolector.txt"
Write-Host "Para verlas en Windows: Programador de tareas (taskschd.msc)"
Write-Host "Para quitarlas: doble clic en quitar_tareas.bat"
Write-Host ""
