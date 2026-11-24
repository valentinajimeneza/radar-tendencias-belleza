# -*- coding: utf-8 -*-
"""
Piezas compartidas entre el entrenamiento, la actualización de la lista y la app.

- senales(): las 29 señales del primer día, con las mismas fórmulas que se usaron para
  seleccionar y evaluar el modelo (modelado/preparar.py, conjunto "contenido").
- Comite: promedio de probabilidades de varios modelos (el modelo elegido el 4-nov).
- razones(): por qué un video quedó arriba, en lenguaje de negocio.
"""
import re

import numpy as np
import pandas as pd

TEMAS = ["maquillaje", "cuidado_piel", "cabello", "unas", "cuerpo_estetica", "producto_marca"]
NOMBRE_TEMA = {"maquillaje": "Maquillaje", "cuidado_piel": "Cuidado de la piel", "cabello": "Cabello",
               "unas": "Uñas", "cuerpo_estetica": "Cuerpo y estética", "producto_marca": "Producto o marca"}

# Columnas crudas que necesita senales()
COLUMNAS = ["vistas_24h", "vistas_12h", "ref_modelo", "likes_24h", "coment_24h", "comcapt_autores_24h",
            "canal_suscriptores", "es_short", "titulo_n_hashtags", "comcapt_compra_24h", "comcapt_intencion_24h",
            "comcapt_receta_24h", "comcapt_len_media_24h", "tema_actual", "duracion_seg", "titulo_len",
            "titulo_n_emojis", "titulo_pregunta", "descripcion_len", "hora_pub_local", "dia_semana_pub"]


def _lg(s):
    return np.log10(pd.Series(s, dtype=float).clip(lower=0) + 1e-3)


def senales(x, medianas=None):
    """Matriz de 29 señales conocidas a las 24 horas (orden fijo).

    `medianas` reemplaza los valores faltantes de seguidores (en el entrenamiento se usó la
    mediana de la población; la app guarda esa mediana para usarla con videos nuevos)."""
    medianas = medianas or {}
    v = x["vistas_24h"].astype(float)
    r = x["ref_modelo"].astype(float)
    X = pd.DataFrame(index=x.index)
    X["arranque"] = _lg(v / r).values
    X["likes_por_vista"] = _lg(x["likes_24h"].fillna(0) / v).values
    X["coment_por_vista"] = _lg(x["coment_24h"].fillna(0) / v).values
    X["personas_comentando"] = np.log1p(x["comcapt_autores_24h"].fillna(0)).values
    X["normal_creador"] = _lg(r).values
    seg = x["canal_suscriptores"].astype(float)
    X["seguidores"] = _lg(seg.fillna(medianas.get("canal_suscriptores", seg.median()))).values
    X["es_short"] = (x["es_short"] == "SI").astype(float).values
    X["hashtags"] = x["titulo_n_hashtags"].fillna(0).astype(float).values
    X["ritmo_final"] = ((v - x["vistas_12h"].astype(float)) / v.clip(lower=1)).clip(0, 1).values
    X["vistas_abs"] = _lg(v).values
    for k in ["compra", "intencion", "receta"]:
        X["com_" + k] = np.log1p(x["comcapt_%s_24h" % k].fillna(0)).values
    X["com_largo"] = np.log1p(x["comcapt_len_media_24h"].fillna(0)).values
    tema = x["tema_actual"].fillna("")
    for k in TEMAS:
        X["tema_" + k] = tema.str.contains(k).astype(float).values
    X["n_temas"] = tema.str.count(",").add(1).where(tema != "", 0).astype(float).values
    X["duracion_log"] = _lg(x["duracion_seg"].fillna(60)).values
    X["titulo_largo"] = x["titulo_len"].fillna(0).astype(float).values
    X["titulo_emojis"] = x["titulo_n_emojis"].fillna(0).astype(float).values
    X["titulo_pregunta"] = (x["titulo_pregunta"] == "SI").astype(float).values
    X["desc_largo_log"] = np.log1p(x["descripcion_len"].fillna(0)).values
    hora = x["hora_pub_local"].fillna(12).astype(float)
    X["hora_sin"] = np.sin(2 * np.pi * hora / 24).values
    X["hora_cos"] = np.cos(2 * np.pi * hora / 24).values
    X["fin_de_semana"] = (x["dia_semana_pub"] >= 5).astype(float).values
    return X


# ------------------------------------------------------------------ modelo
def fabricar(familia, p):
    """Los cuatro tipos de modelo del comité elegido (mismos parámetros que modelado/nov_seleccion.py)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    cw = "balanced" if p.get("balanced") else None
    if familia == "Logística con curvas":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()),
                         ("spl", SplineTransformer(n_knots=p["n_knots"], degree=p["degree"], extrapolation="linear")),
                         ("m", LogisticRegression(C=p["C"], max_iter=5000, class_weight=cw))])
    if familia == "Árbol de decisión":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("m", DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                                      class_weight=cw, random_state=0))])
    if familia == "Gradient boosting (sklearn)":
        return HistGradientBoostingClassifier(learning_rate=p["lr"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
                                              min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2"],
                                              class_weight=cw, random_state=0)
    if familia == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=p["n"], learning_rate=p["lr"], num_leaves=p["num_leaves"],
                                  min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
                                  colsample_bytree=p["colsample"], reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"],
                                  scale_pos_weight=p["spw"], verbose=-1, random_state=0, n_jobs=1)
    raise ValueError(familia)


class Comite:
    """Promedio de probabilidades de los modelos miembros (todos con las 29 señales)."""

    def __init__(self, spec):
        self.spec = spec  # [[familia, parametros, conjunto], ...]

    def fit(self, X, y):
        self.miembros_ = [fabricar(f, p).fit(X.values, y) for f, p, _ in self.spec]
        self.columnas_ = list(X.columns)
        return self

    def puntaje(self, X):
        X = X[self.columnas_].values
        return np.mean([m.predict_proba(X)[:, 1] for m in self.miembros_], axis=0)


# ------------------------------------------------------------------ texto del título
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")


def rasgos_titulo(titulo):
    titulo = titulo or ""
    return {"titulo_len": len(titulo), "titulo_n_emojis": len(_EMOJI.findall(titulo)),
            "titulo_pregunta": "SI" if "?" in titulo else "NO", "titulo_n_hashtags": titulo.count("#")}


# ------------------------------------------------------------------ explicación para negocio
def dec(x, n=1):
    """Número con coma decimal, como se escribe en español."""
    return ("%%.%df" % n % x).replace(".", ",")


def razones(fila, cortes):
    """Hasta tres motivos, en palabras de negocio, de por qué el video quedó arriba."""
    out = []
    arr = fila["vistas_24h"] / fila["ref_modelo"]
    if arr >= cortes["arranque_alto"]:
        out.append("Arrancó %s veces por encima de lo normal de la creadora" % dec(arr))
    elif arr >= 1.5:
        out.append("Arranque %s veces lo normal" % dec(arr))
    lpv = fila["likes_24h"] / max(fila["vistas_24h"], 1)
    if lpv >= cortes["likes_alto"]:
        out.append("El público reacciona mucho (%s likes por cada 100 vistas)" % dec(100 * lpv))
    temas = [NOMBRE_TEMA[t] for t in TEMAS if t in str(fila.get("tema_actual", ""))]
    if "Cabello" in temas:
        out.append("Tema cabello, el que más tendencias produce")
    elif temas:
        out.append("Tema: " + ", ".join(temas[:2]).lower())
    if fila.get("comcapt_compra_24h", 0) > 0 or fila.get("comcapt_intencion_24h", 0) > 0:
        out.append("En los comentarios ya preguntan dónde comprar o dicen que lo van a intentar")
    return out[:3]
