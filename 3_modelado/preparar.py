# -*- coding: utf-8 -*-
"""
PREPARACION PARA EL MODELADO - poblacion, etiquetas y senales (17-oct-2026)

Lee la tabla que produce derivar_tabla.py (copia en modelado/datos/, para no
mover los numeros de los notebooks anteriores) y las etiquetas de
derivados/etiquetas_propuestas.csv + la hoja de revision manual.

Todo lo que entra al modelo tiene que poder saberse al momento de predecir
(24 h, o 48/72 h en la prueba de sensibilidad). El dia 14 solo se usa para
calificar.
"""

import os
import re

import numpy as np
import pandas as pd

PROY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLA = os.path.join(PROY, "modelado", "datos", "tabla_modelado.csv")
PROPUESTAS = os.path.join(PROY, "derivados", "etiquetas_propuestas.csv")
HOJA = os.path.join(PROY, "derivados", "para_etiquetar_valen.csv")
BASE = os.path.join(PROY, "datos", "base_videos_canal.csv")

CORTE, MIN_VISTAS, CORTE_GRIS = 5, 1_000, 3   # "se disparo" y desde donde se revisa el contenido
TOLERANCIA_H = {24: 14, 48: 14, 72: 24}        # ancho maximo del intervalo de lecturas alrededor de la hora de prediccion
                                               # (despues de 48 h los videos se leen cada 12-24 h, no cada 6)
MAX_MINUTOS = 40                               # mas largos: casi siempre transmisiones en vivo
VIVO = "emitiendo en directo|en vivo"
INICIO_PRUEBA = pd.Timestamp("2026-09-25 12:00", tz="UTC")   # la semana nueva: nunca se uso para disenar nada
INICIO_RECOLECCION_FINA = pd.Timestamp("2026-09-23 23:00", tz="UTC")  # desde aqui el descubrimiento corre cada 6 h

limpio = lambda s: s.fillna("").astype(str).str.strip().str.upper()
lg = lambda s: np.log10(pd.Series(s, dtype=float).clip(lower=0) + 1e-3)


# --- Tabla y etiquetas -------------------------------------------------------

def cargar_tabla(ruta=TABLA):
    t = pd.read_csv(ruta, low_memory=False)
    t["pub"] = pd.to_datetime(t.publicado_utc, utc=True, format="ISO8601")
    t["despega"] = (t.multiplo >= CORTE) & (t.vistas_336h >= MIN_VISTAS)
    t["grupo"] = np.select([t.despega, (t.multiplo >= CORTE_GRIS) | (t.multiplo >= CORTE)],
                           ["despego", "zona_gris"], "no_despego")
    return t


def etiquetas():
    """Etiqueta final de tendencia: la revision manual cuando existe; si no, la clasificacion con la guia."""
    e = pd.read_csv(PROPUESTAS, encoding="utf-8-sig", dtype=str).drop_duplicates("video_id", keep="last")
    e["etiqueta"] = limpio(e.etiqueta_propuesta)
    e["fuente"] = "guia"
    if os.path.exists(HOJA):
        h = pd.read_csv(HOJA, encoding="utf-8-sig", dtype=str)
        man = h[limpio(h.ETIQUETA_VALEN) != ""][["video_id", "ETIQUETA_VALEN"]]
        e = e.merge(man, on="video_id", how="left")
        hay = limpio(e.ETIQUETA_VALEN) != ""
        e.loc[hay, "etiqueta"] = limpio(e.ETIQUETA_VALEN)[hay]
        e.loc[hay, "fuente"] = "manual"
        e = e.drop(columns="ETIQUETA_VALEN")
    return e[["video_id", "etiqueta", "fuente", "belleza_propuesta", "confianza", "motivo"]]


def unir_etiquetas(t):
    """Une la etiqueta. Lo que no llego a 3 veces lo normal no se revisa y cuenta como NO."""
    d = t.merge(etiquetas(), on="video_id", how="left")
    sin = d.etiqueta.isna()
    d.loc[sin & (d.grupo == "no_despego"), "etiqueta"] = "NO"
    d.loc[sin & (d.grupo == "no_despego"), "fuente"] = "regla_<3x"
    d.loc[d.etiqueta.isna(), "etiqueta"] = "SIN_ETIQUETA"
    d["tendencia"] = d.etiqueta.eq("SI")
    return d


# --- Referencia del creador sin mirar el futuro ----------------------------------

def referencia_en_el_tiempo(objetivo, t, horas=24, n_ref=20, edad_min_d=7, min_ref=5):
    """'Lo normal del creador' con lo que ya se sabia al momento de predecir.

    derivar_tabla.py calcula la referencia con los 20 videos anteriores leidos a ~14 dias,
    pero algunas de esas lecturas se tomaron DESPUES de la hora de prediccion (un video
    publicado 3 dias antes todavia no tiene sus 14 dias). Aqui solo cuentan las lecturas
    disponibles en pub + horas: las de la linea base tomadas antes de ese momento y las
    de la cohorte que ya cumplieron 7 o 14 dias. `objetivo` son los videos a los que se
    les calcula; `t` es la tabla completa (de ahi salen las lecturas de la cohorte).
    """
    base = pd.read_csv(BASE, usecols=["canal_id", "video_id", "momento_utc", "publicado_utc",
                                      "edad_dias", "es_short", "vistas"], low_memory=False)
    base["disp"] = pd.to_datetime(base.momento_utc, utc=True, format="ISO8601")
    base["pub"] = pd.to_datetime(base.publicado_utc, utc=True, format="ISO8601")
    base = base[base.edad_dias >= edad_min_d].dropna(subset=["vistas", "pub", "disp"])
    # De la cohorte sirven dos lecturas: a 14 dias (exacta) y a 7 dias, que ya se conoce
    # una semana antes y en la mediana trae el 96 % de las vistas a 14 dias.
    propios = []
    for h, dias in (("vistas_336h", 14.0), ("vistas_168h", 7.0)):
        p = t.dropna(subset=[h])[["canal_id", "video_id", "pub", "es_short", h]].rename(columns={h: "vistas"})
        propios.append(p.assign(edad_dias=dias, disp=p.pub + pd.Timedelta(days=dias), prio=0))
    propios = pd.concat(propios, ignore_index=True)
    pool = pd.concat([propios, base[propios.columns[:-1]].assign(prio=1)], ignore_index=True)
    pool["dist"] = (pool.edad_dias - 14).abs()
    por_canal = {c: g for c, g in pool.groupby("canal_id")}
    filas = []
    for v in objetivo[["video_id", "canal_id", "pub"]].itertuples(index=False):
        g = por_canal.get(v.canal_id)
        fila = {"video_id": v.video_id, "ref_pit_n": 0, "ref_pit": np.nan, "ref_pit_iqr": np.nan}
        if g is not None:
            hora = v.pub + pd.Timedelta(hours=horas)
            s = g[(g.pub < v.pub) & (g.disp <= hora) & (g.video_id != v.video_id)]
            if len(s):
                s = s.sort_values(["dist", "prio"]).drop_duplicates("video_id").sort_values("pub").tail(n_ref)
                fila["ref_pit_n"] = len(s)
                if len(s) >= min_ref:
                    fila["ref_pit"] = s.vistas.median()
                    q = s.vistas.quantile([.25, .75]).to_numpy()
                    fila["ref_pit_iqr"] = (q[1] - q[0]) / max(s.vistas.median(), 1)
        filas.append(fila)
    return pd.DataFrame(filas)


# --- Historial del creador (solo resultados ya conocidos) --------------------------

def historial_creador(objetivo, t, horas=24):
    """Cuantos videos del creador ya tenian resultado conocido y cuantos se dispararon.

    El resultado de un video se conoce 14 dias despues de publicado, asi que para un video
    publicado en t solo cuentan los del mismo creador publicados antes de t + horas - 14 d.
    Se suaviza hacia la tasa global (a priori de 2 videos) para que un creador con un solo
    video no quede con 0 % o 100 %. `t` es la tabla completa (todos los videos con resultado).
    """
    ref = t[t.multiplo.notna()].sort_values("pub")
    tasa_global = ref.despega.mean()
    por_canal = {c: g for c, g in ref.groupby("canal_id")}
    out = []
    for v in objetivo[["video_id", "canal_id", "pub"]].itertuples(index=False):
        g = por_canal.get(v.canal_id)
        fila = {"video_id": v.video_id, "hist_n": 0, "hist_tasa_despega": tasa_global,
                "hist_log_multiplo": np.nan}
        if g is not None:
            ok = (g.pub < v.pub + pd.Timedelta(hours=horas) - pd.Timedelta(days=14)) & (g.video_id != v.video_id)
            k = int(ok.sum())
            if k:
                fila.update(hist_n=k, hist_tasa_despega=(g.despega[ok].sum() + 2 * tasa_global) / (k + 2),
                            hist_log_multiplo=np.log10(g.multiplo[ok].clip(lower=1e-3)).median())
        out.append(fila)
    return pd.DataFrame(out)


def construir(horas=24):
    """Poblacion lista para modelar: etiquetas + referencia e historial sin mirar el futuro."""
    t = cargar_tabla()
    d = unir_etiquetas(t)
    pob, embudo = poblacion(d, horas)
    pob = (pob.merge(referencia_en_el_tiempo(pob, t, horas), on="video_id", how="left")
              .merge(historial_creador(pob, t, horas), on="video_id", how="left"))
    # Lo normal del creador para el modelo: con lo que se sabia al predecir; si todavia no hay
    # 5 lecturas disponibles (las dos primeras semanas de recoleccion), la referencia de la tabla.
    pob["ref_modelo"] = pob.ref_pit.fillna(pob.ref_mediana)
    pob["ref_es_pit"] = pob.ref_pit.notna()
    pob["prueba"] = pob.pub >= INICIO_PRUEBA
    return pob.reset_index(drop=True), embudo


# --- Poblacion -------------------------------------------------------------------

def poblacion(d, horas=24, limite_pub=None):
    """Videos que entran al modelo, con lo que se sabe a `horas` de publicados."""
    colombia = d.canal_colombia.isin(["SI", "DUDOSO"])
    con_resultado = d.etiquetable.eq("SI")
    belleza = d.es_belleza.eq("SI")
    real = (d["brecha_%dh" % horas] <= TOLERANCIA_H[horas]) & (d["vistas_%dh" % horas] > 0) & (d.ref_mediana > 0)
    vivo = d.titulo.str.contains(VIVO, case=False, na=False) | (d.duracion_seg >= MAX_MINUTOS * 60)
    m = colombia & con_resultado & belleza & real & ~vivo
    if limite_pub is not None:
        m &= d.pub <= limite_pub
    embudo = [("Videos con t0 limpio", len(d)), ("Creador colombiano o posiblemente colombiano", colombia.sum()),
              ("Ya cumplieron 14 dias (con referencia del creador)", (colombia & con_resultado).sum()),
              ("De belleza (lista de palabras)", (colombia & con_resultado & belleza).sum()),
              ("Con lectura real cerca de las %d h" % horas, (colombia & con_resultado & belleza & real).sum()),
              ("Sin transmisiones en vivo", m.sum())]
    return d[m].copy(), embudo


# --- Senales ---------------------------------------------------------------------

TEMAS = ["maquillaje", "cuidado_piel", "cabello", "unas", "cuerpo_estetica", "producto_marca"]


def senales(x, conjunto="base", horas=24, ref="ref_modelo"):
    """Matriz de senales conocidas a `horas`. Conjuntos acumulativos:

    regla   : solo el arranque
    base    : las 8 senales del avance del 9-oct
    curva   : + forma de la curva dentro del primer dia (ritmo de las ultimas horas)
    conversa: + texto y conversacion de los comentarios
    contenido: + tema, formato, titulo, hora de publicacion
    creador : + historial del creador con resultados ya conocidos
    """
    if conjunto == "esencial":      # contenido sin lo que la ablacion mostro que no aporta
        return senales(x, "contenido", horas, ref).drop(columns=SOBRAN)
    h = horas
    v = x["vistas_%dh" % h].astype(float)
    r = x[ref].astype(float)
    X = pd.DataFrame(index=x.index)
    X["arranque"] = lg(v / r).values
    if conjunto == "regla":
        return X
    X["likes_por_vista"] = lg(x["likes_%dh" % h].fillna(0) / v).values
    X["coment_por_vista"] = lg(x["coment_%dh" % h].fillna(0) / v).values
    aut = x["comcapt_autores_%dh" % min(h, 72)] if "comcapt_autores_%dh" % min(h, 72) in x else x.comcapt_autores_24h
    X["personas_comentando"] = np.log1p(aut.fillna(0)).values
    X["normal_creador"] = lg(r).values
    X["seguidores"] = lg(x.canal_suscriptores.fillna(x.canal_suscriptores.median())).values
    X["es_short"] = (x.es_short == "SI").astype(float).values
    X["hashtags"] = x.titulo_n_hashtags.fillna(0).astype(float).values
    if conjunto == "base":
        return X
    # Forma de la curva: que parte de las vistas del dia llego en la segunda mitad.
    mitad = {24: 12, 48: 24, 72: 48}[h]
    X["ritmo_final"] = ((v - x["vistas_%dh" % mitad].astype(float)) / v.clip(lower=1)).clip(0, 1).values
    X["vistas_abs"] = lg(v).values
    if conjunto == "curva":
        return X
    for k in ["compra", "intencion", "receta"]:
        X["com_" + k] = np.log1p(x["comcapt_%s_24h" % k].fillna(0)).values
    X["com_largo"] = np.log1p(x.comcapt_len_media_24h.fillna(0)).values
    if conjunto == "conversa":
        return X
    tema = x.tema_actual.fillna("")
    for k in TEMAS:
        X["tema_" + k] = tema.str.contains(k).astype(float).values
    X["n_temas"] = tema.str.count(",").add(1).where(tema != "", 0).astype(float).values
    X["duracion_log"] = lg(x.duracion_seg.fillna(60)).values
    X["titulo_largo"] = x.titulo_len.fillna(0).astype(float).values
    X["titulo_emojis"] = x.titulo_n_emojis.fillna(0).astype(float).values
    X["titulo_pregunta"] = (x.titulo_pregunta == "SI").astype(float).values
    X["desc_largo_log"] = np.log1p(x.descripcion_len.fillna(0)).values
    hora = x.hora_pub_local.fillna(12).astype(float)
    X["hora_sin"] = np.sin(2 * np.pi * hora / 24).values
    X["hora_cos"] = np.cos(2 * np.pi * hora / 24).values
    X["fin_de_semana"] = (x.dia_semana_pub >= 5).astype(float).values
    if conjunto == "contenido":
        return X
    X["hist_n_log"] = np.log1p(x.hist_n.fillna(0)).values
    X["hist_tasa_despega"] = x.hist_tasa_despega.fillna(x.hist_tasa_despega.median()).values
    X["creador_colombia_si"] = (x.canal_colombia == "SI").astype(float).values
    X["ref_variabilidad"] = np.log1p(x.ref_pit_iqr.fillna(x.ref_pit_iqr.median())).values if "ref_pit_iqr" in x else 0.0
    return X


CONJUNTOS = ["regla", "base", "curva", "conversa", "contenido", "creador"]
SOBRAN = ["com_compra", "com_intencion", "com_receta", "com_largo", "es_short", "duracion_log", "hashtags",
          "titulo_largo", "titulo_emojis", "titulo_pregunta", "desc_largo_log"]


# --- Texto -----------------------------------------------------------------------

def _normalizar(s):
    import unicodedata
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"https?://\S+", " ", s)


def textos(pob, horas=24, holgura_h=12):
    """Texto conocido al predecir: titulo + descripcion + etiquetas, y los comentarios
    publicados en las primeras `horas` que ya estaban capturados a `horas + holgura_h`
    (la hora de prediccion efectiva, ver la nota sobre la interpolacion de la lectura)."""
    reg = pd.read_csv(os.path.join(PROY, "datos", "registro_videos.csv"),
                      usecols=["video_id", "titulo", "descripcion", "tags"], low_memory=False)
    reg = reg[reg.video_id.isin(pob.video_id)]
    meta = (reg.titulo.fillna("") + " " + reg.descripcion.fillna("") + " " + reg.tags.fillna("")).map(_normalizar)
    out = pd.DataFrame({"video_id": reg.video_id, "texto_meta": meta.values})
    c = pd.read_csv(os.path.join(PROY, "datos", "comentarios.csv"),
                    usecols=["video_id", "texto", "horas_video_al_comentar", "primera_obs_utc"], low_memory=False)
    c = c[c.video_id.isin(pob.video_id)].merge(pob[["video_id", "pub"]], on="video_id")
    c["capt"] = pd.to_datetime(c.primera_obs_utc, utc=True, format="ISO8601", errors="coerce")
    ok = (c.horas_video_al_comentar <= horas) & (c.capt <= c.pub + pd.Timedelta(hours=horas + holgura_h))
    com = c[ok].groupby("video_id").texto.apply(lambda s: " ".join(_normalizar(x) for x in s.fillna("")))
    out["texto_com"] = out.video_id.map(com).fillna("")
    return out
