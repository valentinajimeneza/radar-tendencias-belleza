# -*- coding: utf-8 -*-
"""
Entrena y guarda el modelo que consume la app.

Se corre con el entorno del proyecto (el de la carpeta de arriba):
    ..\\.venv\\Scripts\\python.exe entrenar_modelo.py

Qué produce (en datos_app/):
  modelos.joblib   cuatro comités con la receta elegida el 4-nov (decision_4nov.json):
                   - "evaluado": aprende hasta el 2-oct; es el que se calificó en la prueba (2 a 20-oct).
                   - "produccion": aprende con todo lo etiquetado (6-sep a 20-oct); es el que puntúa videos nuevos.
                   Cada uno para las dos preguntas: «tendencia de belleza» y «se disparó».
  videos.csv       los videos del periodo de prueba puntuados por el modelo "evaluado" (fuera de muestra),
                   con lo que de verdad pasó. Es la lista histórica que muestra la app.
  temas.csv / temas_ventanas.csv   análisis descriptivo de temas.

El script verifica que el modelo "evaluado" reproduce el resultado reportado (AP 0,54 y 0,66).
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

AQUI = os.path.dirname(os.path.abspath(__file__))
PROY = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)
import tendencias as T  # noqa: E402

POB = os.path.join(PROY, "modelado", "datos_4nov", "poblacion_24h.pkl")
DECISION = os.path.join(PROY, "modelado", "resultados_4nov", "decision_4nov.json")
RES = os.path.join(PROY, "modelado", "resultados_4nov")
SALIDA = os.path.join(AQUI, "datos_app")
TZ = "America/Bogota"


def enlace(fila):
    return ("https://www.youtube.com/shorts/" if fila["es_short"] == "SI" else "https://www.youtube.com/watch?v=") + fila["video_id"]


def tabla_app(x, p_t, p_d, cortes, fuente):
    """Una fila por video, con lo que la app muestra."""
    d = pd.DataFrame({
        "video_id": x["video_id"].values,
        "fecha": x["pub"].dt.tz_convert(TZ).dt.strftime("%Y-%m-%d").values,
        "hora": x["pub"].dt.tz_convert(TZ).dt.strftime("%H:%M").values,
        "titulo": x["titulo"].values,
        "creadora": x["canal"].values,
        "canal_id": x["canal_id"].values,
        "enlace": x.apply(enlace, axis=1).values,
        "temas": x["tema_actual"].fillna("").apply(lambda t: ", ".join(T.NOMBRE_TEMA[k] for k in T.TEMAS if k in t)).values,
        "pais": x["canal_colombia"].map({"SI": "Colombia", "DUDOSO": "Posiblemente Colombia"}).fillna("Sin confirmar").values,
        "vistas_24h": x["vistas_24h"].round().values,
        "lo_normal": x["ref_modelo"].round().values,
        "arranque": (x["vistas_24h"] / x["ref_modelo"]).round(2).values,
        "likes_x100": (100 * x["likes_24h"].fillna(0) / x["vistas_24h"]).round(2).values,
        "comentarios_24h": x["coment_24h"].fillna(0).round().values,
        "seguidores": x["canal_suscriptores"].values,
        "punt_tendencia": np.round(p_t, 4),
        "punt_disparo": np.round(p_d, 4),
        "razones": [" · ".join(T.razones(f, cortes)) for _, f in x.iterrows()],
        "vistas_48h": x["vistas_48h"].round().values,
        "multiplo_14d": x["multiplo"].round(2).values if "multiplo" in x else np.nan,
        "se_disparo": np.where(x["despega"], "SI", "NO") if "despega" in x else "",
        "tendencia": x["etiqueta"].values if "etiqueta" in x else "",
        "fuente": fuente,
    })
    # Puesto dentro del día y lista del 10 % de cada día (mínimo 1 video)
    d["puesto_dia"] = d.groupby("fecha")["punt_tendencia"].rank(ascending=False, method="first").astype(int)
    tam = d.groupby("fecha")["video_id"].transform("size")
    d["en_lista"] = np.where(d["puesto_dia"] <= np.maximum(1, np.round(0.10 * tam)), "SI", "NO")
    return d


def main():
    pob = pd.read_pickle(POB)
    spec = json.load(open(DECISION, encoding="utf-8"))["spec"]

    # 0. Las señales de este módulo son idénticas a las que se usaron al seleccionar y evaluar
    sys.path.insert(0, os.path.join(PROY, "modelado"))
    from preparar import senales as senales_originales
    a = T.senales(pob).values
    b = senales_originales(pob, "contenido").values
    assert a.shape == b.shape and np.allclose(a, b, equal_nan=True), "las señales no coinciden con las del modelado"
    print("señales idénticas a las del modelado:", a.shape)

    aprende = pob[pob.periodo != "fresco"]
    prueba = pob[pob.periodo == "fresco"]
    sin_duda = lambda d: d[d.etiqueta != "DUDA"]

    def ajustar(d, y):
        return T.Comite(spec).fit(T.senales(d), y)

    # 1. Modelo evaluado: aprende hasta el 2-oct y se califica en la prueba
    a_t = sin_duda(aprende)
    mod_t = ajustar(a_t, (a_t.etiqueta == "SI").values)
    mod_d = ajustar(aprende, aprende.despega.values)
    p_t, p_d = mod_t.puntaje(T.senales(prueba)), mod_d.puntaje(T.senales(prueba))
    m = (prueba.etiqueta != "DUDA").values
    ap_t = average_precision_score((prueba.etiqueta == "SI").values[m], p_t[m])
    ap_d = average_precision_score(prueba.despega.values, p_d)
    print("prueba: AP tendencia %.3f (reportado 0,540) | AP se disparó %.3f (reportado 0,664)" % (ap_t, ap_d))
    assert abs(ap_t - 0.540) < 0.005 and abs(ap_d - 0.664) < 0.01, "no se reproduce el resultado reportado"

    # 2. Modelo de producción: aprende con todo lo etiquetado
    t_all = sin_duda(pob)
    prod_t = ajustar(t_all, (t_all.etiqueta == "SI").values)
    prod_d = ajustar(pob, pob.despega.values)

    cortes = {"arranque_alto": float((aprende.vistas_24h / aprende.ref_modelo).quantile(0.90)),
              "likes_alto": float((aprende.likes_24h.fillna(0) / aprende.vistas_24h).quantile(0.75))}
    medianas = {c: float(pob[c].median()) for c in ["canal_suscriptores", "vistas_24h", "ref_modelo", "likes_24h",
                                                     "coment_24h", "comcapt_autores_24h", "comcapt_len_media_24h",
                                                     "duracion_seg", "descripcion_len"]}
    medianas["ritmo_12h"] = float((pob.vistas_12h / pob.vistas_24h).median())
    os.makedirs(SALIDA, exist_ok=True)

    videos = tabla_app(prueba, p_t, p_d, cortes, "prueba")
    videos.to_csv(os.path.join(SALIDA, "videos.csv"), index=False, encoding="utf-8")
    lista = videos[videos.en_lista == "SI"]
    print("lista diaria en la prueba: %d videos, %d tendencias, %d se dispararon"
          % (len(lista), (lista.tendencia == "SI").sum(), (lista.se_disparo == "SI").sum()))

    joblib.dump({
        "evaluado": {"tendencia": mod_t, "disparo": mod_d},
        "produccion": {"tendencia": prod_t, "disparo": prod_d},
        "spec": spec, "cortes": cortes, "medianas": medianas,
        # puntajes de la prueba: sirven para ubicar un video nuevo frente a los de un día típico
        "referencia": {"tendencia": np.sort(p_t), "disparo": np.sort(p_d)},
        "metricas": {"ap_tendencia": round(ap_t, 3), "ap_disparo": round(ap_d, 3)},
        "aprende_hasta": "2026-10-02", "produccion_hasta": "2026-10-20",
    }, os.path.join(SALIDA, "modelos.joblib"), compress=3)

    # 3. Temas
    pd.read_csv(os.path.join(RES, "micro_temas_resumen.csv")).to_csv(os.path.join(SALIDA, "temas.csv"), index=False)
    pd.read_csv(os.path.join(RES, "micro_temas_ventanas.csv")).to_csv(os.path.join(SALIDA, "temas_ventanas.csv"), index=False)
    print("listo:", os.listdir(SALIDA))


if __name__ == "__main__":
    main()
