# 3. Modelado y evaluación

Selección del modelo para la pregunta «tendencia de belleza» con la información de las primeras 24 horas
(secciones 6.3 y 7.1 del informe).

| Archivo | Qué es |
|---|---|
| `preparar.py` | Población, etiquetas y las 29 señales; todo lo que entra al modelo se puede saber al momento de predecir |
| `modelos.py` | Las familias de modelos probadas |
| `banco.py` | Reglas comunes: validación agrupada por creadora, métricas (precisión promedio y acierto de la lista del 10 %) y bitácora |
| `nov_seleccion.py` | La selección del 4 de noviembre: búsqueda en 11 familias, recalificación con semillas nuevas, comités y regla de decisión escrita antes del examen |
| `resultados_4nov/` | Resultados de esa selección y del examen: `decision_4nov.json` (el modelo elegido, registrado antes de abrir el periodo de prueba), `seleccion_*.csv`, `prueba_fresca_*.csv` y la parte descriptiva de temas (`micro_*.csv`) |

El protocolo: solo se aprende con videos publicados antes del 2 de octubre; la validación agrupa por creadora para que
el modelo no aprenda «esta creadora siempre pega»; el periodo de prueba (2 al 20 de octubre) se califica una sola vez
con el modelo ya elegido. En `resultados_4nov/seleccion_examen_predicciones.csv` las creadoras aparecen con código.
