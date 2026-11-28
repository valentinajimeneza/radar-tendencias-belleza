# -*- coding: utf-8 -*-
"""
Pone al día la lista de vigilancia con los videos más recientes.

Se corre en el PC que recolecta, con el entorno del proyecto, cuando no hay una corrida del recolector:
    ..\\.venv\\Scripts\\python.exe actualizar_lista.py            (deriva la tabla y puntúa)
    ..\\.venv\\Scripts\\python.exe actualizar_lista.py --sin-derivar   (usa la última tabla derivada)

Qué hace:
  1. Vuelve a derivar la tabla de modelado desde datos/ (solo lee; escribe en _trabajo/).
  2. Toma los videos de belleza de creadoras colombianas o posiblemente colombianas publicados después
     del periodo de prueba que ya tienen su lectura real de las 24 horas.
  3. Calcula «lo normal» de cada creadora con lo que se sabía a las 24 horas, las 29 señales y los
     puntajes del modelo de producción.
  4. Si el video ya cumplió 14 días, agrega lo que de verdad pasó (si se disparó).
  5. Reescribe datos_app/videos.csv conservando el periodo de prueba.
"""
import os
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

AQUI = os.path.dirname(os.path.abspath(__file__))
PROY = os.path.dirname(AQUI)
TRABAJO = os.path.join(AQUI, "_trabajo")
DATOS_APP = os.path.join(AQUI, "datos_app")
sys.path.insert(0, AQUI)
sys.path.insert(0, PROY)
sys.path.insert(0, os.path.join(PROY, "modelado"))
import tendencias as T  # noqa: E402
from entrenar_modelo import tabla_app  # noqa: E402

VIVO = re.compile("emitiendo en directo|en vivo", re.I)


def derivar():
    if os.path.exists(os.path.join(PROY, "datos", "candado.txt")):
        sys.exit("El recolector está corriendo (datos/candado.txt). Vuelva a intentarlo cuando termine.")
    import derivar_tabla as d
    d.SALIDA = TRABAJO
    d.main()


def main():
    t0 = time.time()
    if "--sin-derivar" not in sys.argv:
        derivar()
    import preparar as P
    t = P.cargar_tabla(os.path.join(TRABAJO, "tabla_modelado.csv"))
    M = joblib.load(os.path.join(DATOS_APP, "modelos.joblib"))
    previos = pd.read_csv(os.path.join(DATOS_APP, "videos.csv"), dtype={"fecha": str})
    prueba = previos[previos.fuente == "prueba"]
    corte = pd.Timestamp(M["produccion_hasta"] + " 23:59", tz="America/Bogota").tz_convert("UTC")

    vivo = t.titulo.fillna("").str.contains(VIVO) | (t.duracion_seg >= 40 * 60)
    m = (t.canal_colombia.isin(["SI", "DUDOSO"]) & t.es_belleza.eq("SI") & (t.brecha_24h <= 14)
         & (t.vistas_24h > 0) & (t.ref_mediana > 0) & ~vivo & (t.pub > corte))
    nuevos = t[m].copy()
    if nuevos.empty:
        print("No hay videos nuevos con lectura de 24 horas.")
        return
    ref = P.referencia_en_el_tiempo(nuevos, t, 24)
    nuevos = nuevos.merge(ref, on="video_id", how="left")
    nuevos["ref_modelo"] = nuevos.ref_pit.fillna(nuevos.ref_mediana)

    X = T.senales(nuevos, M["medianas"])
    p_t = M["produccion"]["tendencia"].puntaje(X)
    p_d = M["produccion"]["disparo"].puntaje(X)
    nuevos["etiqueta"] = ""
    d = tabla_app(nuevos, p_t, p_d, M["cortes"], "nuevo")
    sin_resultado = nuevos.multiplo.isna().values
    d.loc[sin_resultado, "se_disparo"] = "PENDIENTE"
    d.loc[sin_resultado, "multiplo_14d"] = np.nan

    pd.concat([prueba, d], ignore_index=True).to_csv(os.path.join(DATOS_APP, "videos.csv"), index=False, encoding="utf-8")
    print("videos nuevos puntuados: %d (publicados del %s al %s), %d ya con resultado a 14 días"
          % (len(d), d.fecha.min(), d.fecha.max(), (~sin_resultado).sum()))
    con = d[d.se_disparo != "PENDIENTE"]
    if len(con) and (con.se_disparo == "SI").any():
        y = (con.se_disparo == "SI").values
        regla = (con.vistas_24h / con.lo_normal).values
        print("seguimiento «se disparó» en videos nuevos: %d videos, %d se dispararon | AP modelo %.3f | AP regla simple %.3f"
              % (len(con), y.sum(), average_precision_score(y, con.punt_disparo), average_precision_score(y, regla)))
    print("listo en %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
