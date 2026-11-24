# 💄 Radar de tendencias de belleza

Prototipo funcional del trabajo de grado *Anticipación de micro-tendencias de belleza en Colombia* (objetivo
específico 5): pone el modelo en manos de quien toma decisiones.

## La pregunta de negocio

> De los videos de belleza que publicaron ayer las creadoras colombianas en YouTube, **¿cuáles debería revisar hoy
> mi equipo porque pueden convertirse en tendencia**, es decir, en algo que la gente quiere hacer o comprar?

Usuario: un equipo de mercadeo o de innovación de una marca de belleza. Decisiones que apoya: qué videos revisar cada
mañana, a qué creadoras contactar, qué productos o técnicas mirar antes que la competencia.

## Qué tiene la app

| Pestaña | Para qué sirve |
|---|---|
| **Lista del día** | El 10 % de los videos de cada día con mayor puntaje, con el motivo y lo que pasó después |
| **Evaluar un video** | Ingresar los datos de las primeras 24 horas de un video y ver si entraría a la lista |
| **Temas** | Qué temas se disparan más que el promedio (descriptivo) |
| **Qué tan confiable es** | Resultados de la prueba, límites y seguimiento con videos posteriores |

## El modelo

- Comité de LightGBM, gradient boosting, logística con curvas y árbol de decisión, con 29 señales del primer día,
  elegido el 4 de noviembre de 2026 antes de abrir el periodo de prueba.
- Prueba (2 al 20 de octubre, fuera de muestra): precisión promedio de 0,54 para «tendencia de belleza» (regla simple:
  0,12) y de 0,66 para «se disparó» (regla simple: 0,55). La lista del 10 % atrapó 56 de 62 tendencias.
- `datos_app/modelos.joblib` guarda dos versiones: la **evaluada** (aprende hasta el 2-oct; puntúa el periodo de prueba)
  y la **de producción** (aprende con todo lo etiquetado hasta el 20-oct; puntúa los videos nuevos).

## Archivos

| Archivo | Qué es |
|---|---|
| `app.py` | La aplicación Streamlit |
| `tendencias.py` | Las 29 señales y el comité (las mismas fórmulas del entrenamiento) |
| `entrenar_modelo.py` | Entrena y guarda los modelos; verifica que se reproduzca el resultado reportado |
| `actualizar_lista.py` | Puntúa los videos más recientes a partir de la recolección |
| `datos_app/` | Modelos y videos ya puntuados (lo único que lee la app) |
| `requirements.txt`, `Dockerfile` | Dependencias con versiones fijas y contenedor para publicarla |

## Uso local

```bat
abrir_app.bat              :: abre la app en http://localhost:8501
actualizar_lista.bat       :: trae los videos nuevos (cuando el recolector no esté corriendo)
```

Para volver a entrenar: `..\.venv\Scripts\python.exe entrenar_modelo.py` (entorno del proyecto).

## Publicarla en Render (gratis)

1. `preparar_subida.bat` arma la carpeta `subir_a_github/` con lo único que se publica.
2. En GitHub, crear un repositorio **privado** y subir el contenido de `subir_a_github/` (los archivos y la carpeta
   `datos_app`).
3. En render.com → **New → Web Service**, conectar ese repositorio; Render detecta el `Dockerfile`. Plan **Free**.
4. En *Environment Variables*: `RADAR_CLAVE` = la clave de acceso y `RADAR_ANONIMO` = `1` (oculta siempre los nombres
   de las creadoras).
5. **Deploy**. La primera construcción tarda unos 10 minutos. En el plan gratis el servicio se duerme tras 15 minutos
   sin visitas y tarda cerca de un minuto en despertar.

Para actualizarla: `actualizar_lista.bat`, luego `preparar_subida.bat`, y subir de nuevo los archivos de `datos_app/`
al repositorio; Render vuelve a publicar solo.

La lista contiene títulos de videos y nombres de canales públicos de YouTube. Por el compromiso de confidencialidad
del anteproyecto, la versión publicada pide clave y oculta los nombres.
