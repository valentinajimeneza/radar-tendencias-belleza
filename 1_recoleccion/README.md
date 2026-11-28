# 1. Recolección

El sistema de extracción de datos del proyecto (sección 5.3 del informe). YouTube no guarda la historia de las vistas
de un video, así que el primer día solo existe si se observa mientras ocurre: el recolector lee los videos nuevos de
las creadoras de belleza para Colombia cuatro veces al día y guarda cada lectura con su marca de tiempo.

| Archivo | Qué es |
|---|---|
| `recolector.py` | El recolector: tres carriles de recolección, contabilidad de la cuota diaria de la API, candado contra corridas simultáneas y clasificación de país de las creadoras. Solo agrega filas a las bitácoras crudas. |
| `programar_tareas.ps1`, `programar_tareas.bat` | Programan las cuatro corridas diarias como tareas de Windows |
| `quitar_tareas.bat` | Quita esas tareas |
| `recolectar.bat`, `recolectar_rapido.bat` | Corren el recolector a mano: la pasada completa o la rápida, que solo lee los videos de menos de 72 horas |
| `consultas_busqueda.txt` | Las búsquedas del carril de descubrimiento |
| `.env.ejemplo` | Plantilla para la clave de la API de YouTube (copiar como `.env`; la clave real no se publica) |
| `requirements.txt` | Versiones fijadas del entorno del proyecto |

Para correrlo hace falta una clave propia de la YouTube Data API v3 y las listas de curaduría de canales, que no se
publican porque identifican a las creadoras. Las bitácoras crudas (`datos/`, cerca de 400 MB) tampoco se publican.
