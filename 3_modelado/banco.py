# -*- coding: utf-8 -*-
"""
BANCO DE EXPERIMENTOS - validacion, metricas, modelos y bitacora (17-oct-2026)

Reglas fijas de todas las corridas:
  - La prueba final (publicados desde el 25-sep 12:00 UTC) no se toca hasta el final.
  - En desarrollo, la validacion cruzada se agrupa por creador (5 grupos x 4 repeticiones):
    un creador nunca esta a la vez en aprender y en validar.
  - Los videos en DUDA no se usan ni para aprender ni para calificar la pregunta de tendencia.
  - La metrica que decide es el area bajo la curva de precision-cobertura (AP). La de negocio,
    el acierto de la lista del 10 % superior (P@10 %).
"""

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")

PROY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROY, "modelado", "resultados")
BITACORA = os.path.join(RES, "bitacora_experimentos.csv")
PARTICIONES = os.path.join(RES, "metricas_por_particion.csv")
os.makedirs(RES, exist_ok=True)

FRAC_LISTA = 0.10
N_GRUPOS, N_REPETICIONES = 5, 4


# --- Metricas ------------------------------------------------------------------

def metricas(y, s, frac=FRAC_LISTA):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n, P = len(y), y.sum()
    k = max(1, int(round(frac * n)))
    top = y[np.argsort(-s, kind="stable")[:k]]
    out = {"ap": average_precision_score(y, s) if P else np.nan,
           "auc": roc_auc_score(y, s) if 0 < P < n else np.nan,
           "p10": top.mean(), "r10": top.sum() / P if P else np.nan,
           "lift10": top.mean() / (P / n) if P else np.nan, "prevalencia": P / n}
    if np.all((s >= 0) & (s <= 1)):
        out["brier"] = brier_score_loss(y, s)
    return out


# --- Particiones -----------------------------------------------------------------

def particiones(y, grupos, n_grupos=N_GRUPOS, n_rep=N_REPETICIONES, agrupar=True):
    """Lista de (repeticion, entrenar, validar)."""
    out = []
    for r in range(n_rep):
        cv = (StratifiedGroupKFold(n_grupos, shuffle=True, random_state=r) if agrupar
              else StratifiedKFold(n_grupos, shuffle=True, random_state=r))
        for a, b in cv.split(np.zeros(len(y)), y, grupos if agrupar else None):
            out.append((r, a, b))
    return out


def validar(modelo, X, y, grupos, splits=None, ajustar=None, pesos=None):
    """Validacion cruzada. `modelo` es un estimador sklearn o una funcion fit->score propia.

    Devuelve las metricas por particion y las predicciones fuera de muestra (una columna por repeticion).
    """
    X = np.asarray(X, dtype=float) if not isinstance(X, pd.DataFrame) else X
    y = np.asarray(y).astype(int)
    splits = splits if splits is not None else particiones(y, grupos)
    filas, oof = [], np.full((len(y), max(r for r, _, _ in splits) + 1), np.nan)
    for r, a, b in splits:
        Xa = X.iloc[a] if isinstance(X, pd.DataFrame) else X[a]
        Xb = X.iloc[b] if isinstance(X, pd.DataFrame) else X[b]
        if ajustar is not None:
            s = ajustar(Xa, y[a], Xb, None if pesos is None else pesos[a])
        else:
            m = clone(modelo)
            m.fit(Xa, y[a]) if pesos is None else m.fit(Xa, y[a], **{_paso_final(m) + "sample_weight": pesos[a]})
            s = m.predict_proba(Xb)[:, 1]
        oof[b, r] = s
        filas.append({"rep": r, **metricas(y[b], s)})
    return pd.DataFrame(filas), oof


def _paso_final(m):
    return (m.steps[-1][0] + "__") if hasattr(m, "steps") else ""


def resumen_cv(tabla, oof=None, y=None):
    out = {}
    for k in ["ap", "auc", "p10", "r10", "lift10", "brier"]:
        if k in tabla:
            out["cv_%s" % k] = tabla[k].mean()
            out["cv_%s_sd" % k] = tabla[k].std()
    if oof is not None:
        out["cv_ap_oof"] = np.mean([average_precision_score(y, oof[:, r]) for r in range(oof.shape[1])])
    return out


# --- Bitacora ------------------------------------------------------------------

def anotar(exp_id, bloque, pregunta, conjunto, modelo, resultado, params=None, nota="", n=None, positivos=None):
    fila = {"exp_id": exp_id, "fecha": time.strftime("%Y-%m-%d %H:%M"), "bloque": bloque,
            "pregunta": pregunta, "conjunto": conjunto, "modelo": modelo,
            "params": json.dumps(params or {}, ensure_ascii=False, default=str),
            "n": n, "positivos": positivos, **{k: (round(v, 4) if isinstance(v, (float, np.floating)) else v)
                                                for k, v in resultado.items()}, "nota": nota}
    df = pd.DataFrame([fila])
    if os.path.exists(BITACORA):
        viejo = pd.read_csv(BITACORA)
        viejo = viejo[viejo.exp_id != exp_id]
        df = pd.concat([viejo, df], ignore_index=True)
    df.to_csv(BITACORA, index=False, encoding="utf-8-sig")
    return fila


def guardar_particiones(exp_id, tabla):
    """Metricas de cada particion, para comparar dos modelos en las MISMAS particiones."""
    t = tabla.assign(exp_id=exp_id, particion=range(len(tabla)))
    if os.path.exists(PARTICIONES):
        viejo = pd.read_csv(PARTICIONES)
        t = pd.concat([viejo[viejo.exp_id != exp_id], t], ignore_index=True)
    t.to_csv(PARTICIONES, index=False)


def comparar(exp_a, exp_b, metrica="ap", n_train_frac=0.8):
    """Prueba t corregida para validacion cruzada repetida (Nadeau y Bengio, 2003).

    Las particiones comparten datos, asi que la varianza de la diferencia se corrige por
    (1/J + n_validar/n_aprender). Devuelve diferencia media, t, valor p (dos colas) y la
    fraccion de particiones en que A gana.
    """
    from scipy import stats
    t = pd.read_csv(PARTICIONES)
    a = t[t.exp_id == exp_a].sort_values("particion")[metrica].to_numpy()
    b = t[t.exp_id == exp_b].sort_values("particion")[metrica].to_numpy()
    dif = a - b
    J = len(dif)
    var = dif.var(ddof=1) * (1 / J + (1 - n_train_frac) / n_train_frac)
    tt = dif.mean() / np.sqrt(var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(tt), df=J - 1)
    return {"a": exp_a, "b": exp_b, "dif": dif.mean(), "t": tt, "p": p, "gana_a": (dif > 0).mean()}


# --- Bootstrap por creador -----------------------------------------------------------

def bootstrap_creador(y, puntajes, grupos, veces=2000, semilla=7, frac=FRAC_LISTA, lista=None):
    """Intervalo del 90 % de cada metrica re-muestreando creadores.

    `puntajes` es un dict nombre -> puntaje; tambien devuelve la diferencia de cada uno contra
    el primero, para saber si la mejora se sostiene.
    """
    y = np.asarray(y).astype(int)
    unicos = pd.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in unicos}
    rng = np.random.default_rng(semilla)
    nombres = list(puntajes)
    res = {n: {"ap": [], "p10": []} for n in nombres}
    for _ in range(veces):
        ii = np.concatenate([idx[g] for g in rng.choice(unicos, len(unicos))])
        if y[ii].sum() == 0:
            continue
        for n in nombres:
            s = np.asarray(puntajes[n])[ii]
            if lista is not None and n in lista:      # lista con corte fijo: acierto = aciertos / tamano
                l = np.asarray(lista[n])[ii]
                p = (y[ii] & l).sum() / max(l.sum(), 1)
            else:
                p = metricas(y[ii], s, frac)["p10"]
            res[n]["ap"].append(average_precision_score(y[ii], s))
            res[n]["p10"].append(p)
    filas = []
    base = nombres[0]
    for n in nombres:
        ap, p10 = np.array(res[n]["ap"]), np.array(res[n]["p10"])
        dap, dp = ap - np.array(res[base]["ap"]), p10 - np.array(res[base]["p10"])
        filas.append({"modelo": n, "ap_lo": np.percentile(ap, 5), "ap_hi": np.percentile(ap, 95),
                      "p10_lo": np.percentile(p10, 5), "p10_hi": np.percentile(p10, 95),
                      "dif_ap_vs_%s" % base: dap.mean(), "dif_ap_lo": np.percentile(dap, 5), "dif_ap_hi": np.percentile(dap, 95),
                      "prob_mejor_ap": (dap > 0).mean(), "dif_p10_lo": np.percentile(dp, 5),
                      "dif_p10_hi": np.percentile(dp, 95), "prob_mejor_p10": (dp > 0).mean()})
    return pd.DataFrame(filas)
