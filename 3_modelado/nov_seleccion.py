# -*- coding: utf-8 -*-
"""
SELECCION DE MODELOS DEL 4-NOV (tendencia, 24 h) - busqueda amplia en esta maquina.

Protocolo (igual de estricto que el 17-oct, con mas datos y mas busqueda):
  1. Solo se usa lo publicado ANTES del 2-oct 12:00 UTC (desarrollo + prueba del 17-oct), sin DUDA.
  2. Busqueda: 11 familias, cada una con Optuna; validacion agrupada por creadora 5 grupos x 2 repeticiones
     (semillas 10 y 11). El conjunto de senales (contenido / + historial de la creadora) tambien se busca.
  3. Re-calificacion: las 3 mejores configuraciones de cada familia con semillas NUEVAS (0-3, 5x4).
     Asi no gana la que tuvo suerte en la busqueda.
  4. Comites: todas las combinaciones de 2 a 4 de los mejores de cada familia (promedio de probabilidades),
     calificadas con las predicciones fuera de muestra del paso 3.
  5. Confirmacion: los 6 mejores comites, los 4 mejores modelos solos y el comite del 17-oct, con semillas
     NUEVAS otra vez (20-23). Regla de decision escrita antes: gana el mayor AP; si otro esta a menos de 0,005
     y tiene menos miembros, gana el mas simple.
  6. La decision se guarda en resultados_4nov/decision_4nov.json ANTES de mirar las semanas del 2 al 20-oct.

    python modelado/nov_seleccion.py buscar      (pasos 1-6)
    python modelado/nov_seleccion.py examen      (califica una sola vez en 2-20 oct)
"""
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import optuna
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nov_poblacion as N   # noqa: E402
import banco as B           # noqa: E402
import preparar as P        # noqa: E402

RES = N.RES
DECISION = os.path.join(RES, "decision_4nov.json")
ENSAYOS = {"Logística": 40, "Logística con curvas": 60, "Árbol de decisión": 40, "Bosque aleatorio": 80,
           "Árboles extremos": 80, "Gradient boosting (sklearn)": 100, "LightGBM": 200, "XGBoost": 200,
           "Vecinos": 40, "SVM": 40, "Red neuronal": 60, "Bayes ingenuo": 2}


# --- Fabricas de modelos (n_jobs=1: las busquedas corren 8 en paralelo) --------------------------

def _esc(m):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()), ("m", m)])


def _crudo(m):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", m)])


def fabricar(familia, p):
    cw = "balanced" if p.get("balanced") else None
    if familia == "Logística":
        return _esc(LogisticRegression(C=p["C"], penalty=p["penalty"], solver="liblinear", class_weight=cw, max_iter=5000))
    if familia == "Logística con curvas":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()),
                         ("spl", SplineTransformer(n_knots=p["n_knots"], degree=p["degree"], extrapolation="linear")),
                         ("m", LogisticRegression(C=p["C"], max_iter=5000, class_weight=cw))])
    if familia == "Árbol de decisión":
        return _crudo(DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], class_weight=cw, random_state=0))
    if familia in ("Bosque aleatorio", "Árboles extremos"):
        cls = RandomForestClassifier if familia == "Bosque aleatorio" else ExtraTreesClassifier
        return _crudo(cls(n_estimators=p["n"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                          max_features=p["max_features"], class_weight="balanced_subsample" if p.get("balanced") else None,
                          n_jobs=1, random_state=0))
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
    if familia == "XGBoost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=p["n"], learning_rate=p["lr"], max_depth=p["max_depth"],
                                 min_child_weight=p["mcw"], subsample=p["subsample"], colsample_bytree=p["colsample"],
                                 gamma=p["gamma"], reg_lambda=p["reg_lambda"], scale_pos_weight=p["spw"],
                                 eval_metric="logloss", tree_method="hist", random_state=0, n_jobs=1)
    if familia == "Vecinos":
        return _esc(KNeighborsClassifier(n_neighbors=p["k"], weights=p["pesos"]))
    if familia == "SVM":
        return _esc(SVC(C=p["C"], gamma=p["gamma"], probability=True, class_weight=cw, random_state=0))
    if familia == "Red neuronal":
        return _esc(MLPClassifier(hidden_layer_sizes=tuple(p["capas"]), alpha=p["alpha"], learning_rate_init=p["lr"],
                                  max_iter=1000, random_state=0))
    if familia == "Bayes ingenuo":
        return _esc(GaussianNB())
    raise ValueError(familia)


CAPAS = {"8": [8], "16": [16], "32": [32], "64": [64], "32-16": [32, 16], "64-32": [64, 32]}


def espacio(familia, t):
    """Combinaciones de hiperparametros que Optuna puede probar en cada familia."""
    s = t.suggest_categorical
    f = t.suggest_float
    i = t.suggest_int
    if familia == "Logística":
        return {"C": f("C", 1e-3, 100, log=True), "penalty": s("penalty", ["l1", "l2"]), "balanced": s("balanced", [False, True])}
    if familia == "Logística con curvas":
        return {"C": f("C", 1e-3, 30, log=True), "n_knots": i("n_knots", 3, 10), "degree": i("degree", 2, 3),
                "balanced": s("balanced", [False, True])}
    if familia == "Árbol de decisión":
        return {"max_depth": i("max_depth", 2, 10), "min_samples_leaf": i("min_samples_leaf", 5, 150, log=True),
                "balanced": s("balanced", [False, True])}
    if familia in ("Bosque aleatorio", "Árboles extremos"):
        return {"n": i("n", 100, 1000, log=True), "max_depth": i("max_depth", 3, 20), "min_samples_leaf": i("min_samples_leaf", 1, 60, log=True),
                "max_features": f("max_features", 0.1, 1.0), "balanced": s("balanced", [False, True])}
    if familia == "Gradient boosting (sklearn)":
        return {"lr": f("lr", 0.005, 0.3, log=True), "max_iter": i("max_iter", 50, 800, log=True),
                "max_leaf_nodes": i("max_leaf_nodes", 3, 63, log=True), "min_samples_leaf": i("min_samples_leaf", 5, 150, log=True),
                "l2": f("l2", 1e-3, 30, log=True), "balanced": s("balanced", [False, True])}
    if familia == "LightGBM":
        return {"n": i("n", 50, 2000, log=True), "lr": f("lr", 0.003, 0.2, log=True), "num_leaves": i("num_leaves", 2, 64, log=True),
                "min_child_samples": i("min_child_samples", 5, 150, log=True), "subsample": f("subsample", 0.4, 1.0),
                "colsample": f("colsample", 0.3, 1.0), "reg_lambda": f("reg_lambda", 1e-3, 30, log=True),
                "reg_alpha": f("reg_alpha", 1e-3, 30, log=True), "spw": f("spw", 1, 20, log=True)}
    if familia == "XGBoost":
        return {"n": i("n", 50, 2000, log=True), "lr": f("lr", 0.003, 0.2, log=True), "max_depth": i("max_depth", 1, 8),
                "mcw": f("mcw", 0.5, 30, log=True), "subsample": f("subsample", 0.4, 1.0), "colsample": f("colsample", 0.3, 1.0),
                "gamma": f("gamma", 1e-3, 5, log=True), "reg_lambda": f("reg_lambda", 1e-2, 30, log=True), "spw": f("spw", 1, 20, log=True)}
    if familia == "Vecinos":
        return {"k": i("k", 5, 250, log=True), "pesos": s("pesos", ["uniform", "distance"])}
    if familia == "SVM":
        return {"C": f("C", 1e-2, 100, log=True), "gamma": f("gamma", 1e-4, 1, log=True), "balanced": s("balanced", [False, True])}
    if familia == "Red neuronal":
        return {"capas": CAPAS[s("capas", list(CAPAS))], "alpha": f("alpha", 1e-4, 30, log=True), "lr": f("lr", 1e-4, 1e-2, log=True)}
    return {}


# --- Datos y validacion ---------------------------------------------------------------------

def datos():
    pob = N.poblacion(24)
    d = pob[(pob.periodo != "fresco") & (pob.etiqueta != "DUDA")].reset_index(drop=True)
    X = {c: P.senales(d, c).values for c in ("contenido", "creador")}
    return d, X, d.tendencia.values.astype(int), d.canal_id.values


def particiones(y, g, semillas):
    out = []
    for r, sem in enumerate(semillas):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=sem)
        for a, b in cv.split(np.zeros(len(y)), y, g):
            out.append((r, a, b))
    return out


def calificar(fab, X, y, splits):
    """AP promedio de las particiones y predicciones fuera de muestra (una columna por repeticion)."""
    oof = np.full((len(y), max(r for r, _, _ in splits) + 1), np.nan)
    aps = []
    for r, a, b in splits:
        m = fab().fit(X[a], y[a])
        s = m.predict_proba(X[b])[:, 1]
        oof[b, r] = s
        aps.append(B.metricas(y[b], s)["ap"])
    return float(np.mean(aps)), oof


def ap_oof(oof, y):
    """AP de las predicciones fuera de muestra, promediada entre repeticiones."""
    return float(np.mean([B.metricas(y, oof[:, r])["ap"] for r in range(oof.shape[1])]))


class Comite(ClassifierMixin, BaseEstimator):
    """Promedio de probabilidades de varios modelos (cada uno con su propio conjunto de senales)."""
    def __init__(self, miembros=None, columnas=None):
        self.miembros, self.columnas = miembros, columnas

    def fit(self, X, y):
        self.ms_ = [fabricar(f, p).fit(X[c], y) for (f, p), c in zip(self.miembros, self.columnas)]
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X[c])[:, 1] for m, c in zip(self.ms_, self.columnas)], axis=0)
        return np.column_stack([1 - p, p])


# --- Busqueda -----------------------------------------------------------------------------------

def buscar():
    t0 = time.time()
    d, X, y, g = datos()
    print("Aprender/validar: %d videos, %d tendencias, %d creadoras" % (len(y), y.sum(), len(set(g))))
    sp_busqueda = particiones(y, g, [10, 11])
    sp_reeval = particiones(y, g, [0, 1, 2, 3])
    sp_conf = particiones(y, g, [20, 21, 22, 23])

    # 2. Optuna por familia
    todos, resumen = [], []
    for familia, n in ENSAYOS.items():
        def objetivo(t, familia=familia):
            p = espacio(familia, t)
            conj = t.suggest_categorical("conjunto", ["contenido", "creador"])
            t.set_user_attr("p", p)
            ap, _ = calificar(lambda: fabricar(familia, p), X[conj], y, sp_busqueda)
            return ap
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        st.optimize(objetivo, n_trials=n, n_jobs=8, catch=(Exception,))
        ok = [t for t in st.trials if t.value is not None]
        for t in ok:
            todos.append({"familia": familia, "ensayo": t.number, "ap_busqueda": t.value, "conjunto": t.params["conjunto"],
                          "params": json.dumps(t.user_attrs["p"])})
        vals = np.array([t.value for t in ok])
        resumen.append({"familia": familia, "ensayos": len(ok), "ap_mejor_busqueda": vals.max(), "ap_mediana_busqueda": np.median(vals)})
        print("  %-28s %4d ensayos  mejor %.3f  mediana %.3f  (%ds)" % (familia, len(ok), vals.max(), np.median(vals), time.time() - t0))
    todos = pd.DataFrame(todos)
    todos.to_csv(os.path.join(RES, "seleccion_ensayos.csv"), index=False)

    # 3. Re-calificar las 3 mejores de cada familia con semillas nuevas
    reeval, oofs = [], {}
    for familia, grp in todos.groupby("familia", sort=False):
        for _, fila in grp.sort_values("ap_busqueda", ascending=False).head(3).iterrows():
            p = json.loads(fila.params)
            if familia == "Red neuronal" and isinstance(p.get("capas"), list):
                pass
            ap, oof = calificar(lambda: fabricar(familia, p), X[fila.conjunto], y, sp_reeval)
            clave = "%s #%d" % (familia, fila.ensayo)
            oofs[clave] = oof
            reeval.append({"clave": clave, "familia": familia, "conjunto": fila.conjunto, "params": fila.params,
                           "ap_busqueda": fila.ap_busqueda, "ap_reeval": ap})
    reeval = pd.DataFrame(reeval)
    mejores = reeval.sort_values("ap_reeval", ascending=False).drop_duplicates("familia")
    resumen = pd.DataFrame(resumen).merge(mejores[["familia", "ap_reeval", "conjunto", "params"]], on="familia")
    resumen = resumen.sort_values("ap_reeval", ascending=False)
    resumen.to_csv(os.path.join(RES, "seleccion_familias.csv"), index=False)
    print("\nMejor de cada familia (re-calificado con semillas nuevas):")
    print(resumen[["familia", "ensayos", "ap_mejor_busqueda", "ap_reeval", "conjunto"]].round(3).to_string(index=False))

    # 4. Comites de 2 a 4 entre los mejores de cada familia
    claves = list(mejores.clave)
    comites = []
    for k in (2, 3, 4):
        for combo in itertools.combinations(claves, k):
            oof = np.mean([oofs[c] for c in combo], axis=0)
            comites.append({"miembros": combo, "n": k, "ap_oof": ap_oof(oof, y)})
    comites = pd.DataFrame(comites).sort_values("ap_oof", ascending=False)
    comites["nombre"] = comites.miembros.map(lambda m: " + ".join(c.split(" #")[0] for c in m))
    comites[["nombre", "n", "ap_oof"]].to_csv(os.path.join(RES, "seleccion_comites.csv"), index=False)
    print("\nMejores comites (predicciones fuera de muestra):")
    print(comites.head(8)[["nombre", "ap_oof"]].round(3).to_string(index=False))

    # 5. Confirmacion con semillas nuevas: 6 comites, 4 modelos solos, y el comite del 17-oct
    info = reeval.set_index("clave")
    Xdf = {c: v for c, v in X.items()}
    cand = {}
    for _, f in comites.head(6).iterrows():
        cand["Comité: " + f.nombre] = [(info.loc[c, "familia"], json.loads(info.loc[c, "params"]), info.loc[c, "conjunto"]) for c in f.miembros]
    for _, f in mejores.head(4).iterrows():
        cand["Solo: " + f.familia] = [(f.familia, json.loads(f.params), f.conjunto)]
    dec17 = json.load(open(os.path.join(P.PROY, "modelado", "resultados", "decision_previa.json"), encoding="utf-8"))["tendencia"]["candidatos"]
    l, b_, s_ = dec17["LightGBM optimizado"][1], dec17["Bosque optimizado"][1], dec17["Logistica con curvas optimizada"][1]
    cand["Comité del 17-oct (re-entrenado)"] = [
        ("LightGBM", {"n": l["n_estimators"], "lr": l["learning_rate"], "num_leaves": l["num_leaves"], "min_child_samples": l["min_child_samples"],
                      "subsample": l["subsample"], "colsample": l["colsample_bytree"], "reg_lambda": l["reg_lambda"],
                      "reg_alpha": l["reg_alpha"], "spw": l["scale_pos_weight"]}, "contenido"),
        ("Bosque aleatorio", {"n": b_["n"], "max_depth": b_["max_depth"], "min_samples_leaf": b_["min_samples_leaf"],
                              "max_features": b_["max_features"], "balanced": b_["balanced"]}, "contenido"),
        ("Logística con curvas", {"C": s_["C"], "n_knots": s_["n_knots"], "degree": s_["degree"], "balanced": s_["balanced"]}, "contenido")]
    conf = []
    for nombre, miembros in cand.items():
        cols = [m[2] for m in miembros]
        fab = lambda miembros=miembros, cols=cols: Comite([(f, p) for f, p, _ in miembros], cols)
        aps = []
        for r, a, b in sp_conf:
            m = fab().fit({c: Xdf[c][a] for c in Xdf}, y[a])
            aps.append(B.metricas(y[b], m.predict_proba({c: Xdf[c][b] for c in Xdf})[:, 1])["ap"])
        conf.append({"candidato": nombre, "miembros": len(miembros), "ap_confirmacion": float(np.mean(aps)),
                     "ap_sd": float(np.std(aps)), "spec": json.dumps(miembros)})
        print("  confirmación %-70s %.3f" % (nombre, np.mean(aps)))
    conf = pd.DataFrame(conf).sort_values("ap_confirmacion", ascending=False).reset_index(drop=True)
    conf.to_csv(os.path.join(RES, "seleccion_confirmacion.csv"), index=False)

    # 6. Regla de decision y registro ANTES del examen
    nuevos = conf[~conf.candidato.str.contains("17-oct")]
    top = nuevos.iloc[0]
    cerca = nuevos[(nuevos.ap_confirmacion >= top.ap_confirmacion - 0.005) & (nuevos.miembros < top.miembros)]
    elegido = cerca.sort_values(["miembros", "ap_confirmacion"], ascending=[True, False]).iloc[0] if len(cerca) else top
    dec = {"fecha": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
           "regla": "Mayor AP en la confirmacion (semillas 20-23, 5x4 agrupado por creadora); si otro candidato nuevo esta a "
                    "menos de 0,005 y tiene menos miembros, gana el mas simple. Decidido sin mirar las semanas del 2 al 20-oct.",
           "elegido": elegido.candidato, "ap_confirmacion": elegido.ap_confirmacion, "spec": json.loads(elegido.spec),
           "comite_17oct_ap_confirmacion": float(conf[conf.candidato.str.contains("17-oct")].ap_confirmacion.iloc[0]),
           "datos": {"videos": int(len(y)), "tendencias": int(y.sum()), "creadoras": int(len(set(g)))},
           "minutos": round((time.time() - t0) / 60, 1)}
    json.dump(dec, open(DECISION, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nDECISION REGISTRADA:", dec["elegido"], "| AP confirmación %.3f (comité 17-oct %.3f) | %.1f min"
          % (dec["ap_confirmacion"], dec["comite_17oct_ap_confirmacion"], dec["minutos"]))


# --- Examen (una sola vez) ---------------------------------------------------------------------------

def examen():
    dec = json.load(open(DECISION, encoding="utf-8"))
    conf = pd.read_csv(os.path.join(RES, "seleccion_confirmacion.csv"))
    pob = N.poblacion(24)
    a = pob[(pob.periodo != "fresco") & (pob.etiqueta != "DUDA")].reset_index(drop=True)
    b = pob[(pob.periodo == "fresco") & (pob.etiqueta != "DUDA")].reset_index(drop=True)
    Xa = {c: P.senales(a, c).values for c in ("contenido", "creador")}
    Xb = {c: P.senales(b, c).values for c in ("contenido", "creador")}
    y, ya = b.tendencia.values.astype(int), a.tendencia.values.astype(int)
    punt = {"Regla simple": P.senales(b, "regla").arranque.values}
    import modelos as M
    lg = M.logistica().fit(P.senales(a, "base").values, ya)
    punt["Logística sencilla (9-oct)"] = lg.predict_proba(P.senales(b, "base").values)[:, 1]
    for _, f in conf.iterrows():
        miembros = json.loads(f.spec)
        m = Comite([(fa, p) for fa, p, _ in miembros], [c for _, _, c in miembros]).fit(Xa, ya)
        nombre = f.candidato + ("  <- ELEGIDO" if f.candidato == dec["elegido"] else "")
        punt[nombre] = m.predict_proba(Xb)[:, 1]
    filas = []
    for k, s in punt.items():
        o = np.argsort(-s)
        filas.append({"modelo": k, **B.metricas(y, s), "top10": int(y[o[:10]].sum()), "top30": int(y[o[:30]].sum())})
    t = pd.DataFrame(filas)
    base = [k for k in punt if k.startswith("Comité del 17-oct")][0]
    orden = [base] + [k for k in punt if k != base]
    bt = B.bootstrap_creador(y, {k: punt[k] for k in orden}, b.canal_id.values, veces=2000)
    t = t.merge(bt, on="modelo")
    t.to_csv(os.path.join(RES, "seleccion_examen.csv"), index=False)
    pred = b[["video_id", "canal", "titulo", "etiqueta", "tendencia", "multiplo", "canal_colombia"]].copy()
    pred["puntaje_elegido"] = punt[[k for k in punt if k.endswith("ELEGIDO")][0]]
    pred["puntaje_17oct"] = punt[base]
    pred.to_csv(os.path.join(RES, "seleccion_examen_predicciones.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print("Examen 2-20 oct:", len(b), "videos,", y.sum(), "tendencias")
    print(t[["modelo", "ap", "ap_lo", "ap_hi", "p10", "r10", "top10", "top30", "dif_ap_lo", "dif_ap_hi", "prob_mejor_ap"]].round(3).to_string(index=False))


if __name__ == "__main__":
    {"buscar": buscar, "examen": examen}[sys.argv[1]]()
