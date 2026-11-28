# 2. Tabla de modelado

`derivar_tabla.py` convierte las bitácoras crudas en una fila por video (sección 5.4 del informe):

- la trayectoria de vistas remuestreada a horas fijas desde la publicación (6 horas a 14 días);
- lo normal de cada creadora, calculado solo con lecturas que ya existían al momento de predecir;
- el múltiplo a 14 días (vistas ÷ lo normal de la creadora), que define «se disparó en vistas»;
- las señales del primer día: arranque, reacción del público, tema y comentarios tempranos.

Es un paso aparte de la recolección a propósito: las bitácoras guardan solo datos crudos, así que el horizonte, el
vocabulario o la referencia se pueden cambiar sin volver a recolectar.
