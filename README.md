# 💄 Radar de tendencias de belleza

Materiales del trabajo de grado **«Anticipación de micro-tendencias de belleza en Colombia mediante clasificación
supervisada de engagement temprano y patrones narrativos en redes sociales»**, Maestría en Ciencia de Datos,
Universidad Pontificia Bolivariana, 2026.

- **Autora:** Valentina Jiménez Álvarez
- **Director:** Antonio Escamilla Pinilla, PhD
- **Prototipo en línea:** <https://radar-tendencias-belleza.onrender.com/> (la clave de acceso está en el Anexo B
  del informe; en el plan gratuito de Render la primera carga puede tardar cerca de un minuto)

## La pregunta de negocio

> De los videos de belleza que publicaron ayer las creadoras colombianas en YouTube, **¿cuáles debería revisar hoy un
> equipo de mercadeo porque pueden convertirse en tendencia**, es decir, en algo que la gente quiere hacer o comprar?

Las marcas suelen enterarse de una tendencia cuando ya se masificó. El proyecto evalúa si las señales del **primer
día** de un video bastan para anticiparla.

## Qué se hizo, en cuatro pasos

1. **Recolección.** Un sistema de extracción de datos sobre la API de YouTube observó los videos nuevos de creadoras
   de belleza para Colombia cuatro veces al día, entre el 7 de septiembre y el 17 de noviembre de 2026: 39.252
   videos, más de un millón de lecturas y 562.603 comentarios.
2. **Tabla de modelado.** Cada video se comparó con lo normal de su propia creadora y se resumió en 29 señales de
   las primeras 24 horas. Se definieron dos resultados: que el video **se disparara en vistas** (al menos cinco
   veces lo normal de la creadora a los 14 días) y que fuera una **tendencia de belleza** (algo que se puede hacer o
   comprar).
3. **Modelado y evaluación.** Se eligió un comité de modelos (LightGBM, gradient boosting, logística con curvas y
   árbol de decisión) antes de abrir el periodo de prueba, y se evaluó una sola vez con videos del 2 al 20 de octubre.
4. **Prototipo.** El modelo se llevó a una aplicación que entrega cada mañana la lista de videos a revisar.

## Resultados principales

| Resultado (periodo de prueba) | Comité elegido | Regla simple (solo arranque) |
|---|---|---|
| «Se disparó en vistas», precisión promedio | **0,66** | 0,55 |
| «Tendencia de belleza», precisión promedio | **0,54** | 0,12 |
| Seguimiento con videos posteriores (21-oct a 17-nov), «se disparó en vistas» | **0,62** | 0,48 |

Una lista con el 10 % de los videos de mayor puntaje reúne el 70 % de los que se disparan en vistas. Frente a una
regla que vigila a las creadoras que ya tuvieron tendencias, la ventaja del comité es moderada e incierta; el
informe discute esta y las demás limitaciones.

## Cómo está organizado el repositorio

| Carpeta | Qué contiene | Capítulo del informe |
|---|---|---|
| [`1_recoleccion/`](1_recoleccion/) | El recolector, la programación de las tareas en Windows y la plantilla para la clave de la API | 5.3 |
| [`2_tabla_de_modelado/`](2_tabla_de_modelado/) | La derivación de la tabla con una fila por video, las 29 señales y la etiqueta «se disparó en vistas» | 5.4 |
| [`3_modelado/`](3_modelado/) | Selección y evaluación del comité, con la decisión registrada antes del periodo de prueba | 6.3 y 7.1 |
| [`4_cuadernos/`](4_cuadernos/) | Cuadernos de Jupyter con el análisis paso a paso, ya ejecutados | 7.1 |
| [`5_informe/`](5_informe/) | Los programas que calculan las cifras y generan las figuras del informe | — |
| raíz | El prototipo: `app.py`, `tendencias.py`, `entrenar_modelo.py`, `actualizar_lista.py`, `datos_app/` y el `Dockerfile` | 6.5 |

## Cómo leer los cuadernos sin instalar nada

GitHub muestra los cuadernos con sus tablas y gráficos: basta con abrirlos en [`4_cuadernos/`](4_cuadernos/).

| Cuaderno | De qué trata |
|---|---|
| [`01_exploracion_api_youtube.ipynb`](4_cuadernos/01_exploracion_api_youtube.ipynb) | Qué entrega la API de YouTube y cuánto cuesta cada consulta |
| [`02_construccion_del_dataset.ipynb`](4_cuadernos/02_construccion_del_dataset.ipynb) | Por qué la unidad de observación es el video y cómo se arma el conjunto de datos |
| [`03_resumen_de_datos.ipynb`](4_cuadernos/03_resumen_de_datos.ipynb) | Qué se había recolectado a finales de septiembre |
| [`04_seleccion_y_evaluacion_de_modelos.ipynb`](4_cuadernos/04_seleccion_y_evaluacion_de_modelos.ipynb) | Selección del comité, evaluación en el periodo de prueba y lectura crítica del resultado |

Los cuadernos muestran las cifras del momento en que se ejecutaron; las cifras finales son las del informe.

## Datos y confidencialidad

- **Las bitácoras de datos crudos no se publican:** ocupan cerca de 400 MB y contienen comentarios de usuarios de
  YouTube. Los programas documentan su estructura.
- **Los nombres de las creadoras se reemplazaron por un código** («Creadora 14») en todo el repositorio, como en el
  prototipo. Los títulos y enlaces de los videos se conservan porque son públicos.
- **La clave de la API no se publica.** `1_recoleccion/.env.ejemplo` muestra dónde va.

## Cómo reproducir

Requiere Python 3.10 o superior.

```bash
# Prototipo (lee solo datos_app/, no necesita la API)
pip install -r requirements.txt
streamlit run app.py

# Con Docker, como en Render
docker build -t radar . && docker run -p 8501:8501 radar
```

La recolección, la derivación y el modelado necesitan las bitácoras crudas y una clave propia de la API de YouTube:
ver el README de cada carpeta y `1_recoleccion/requirements.txt` (versiones fijadas del entorno del proyecto).

## Uso de inteligencia artificial

El código se escribió con Claude (Anthropic) como asistente de programación; se ejecutó, se revisó y sus resultados
se verificaron contra los datos. El informe (sección 1.2) detalla todos los usos de herramientas de IA en el proyecto.
