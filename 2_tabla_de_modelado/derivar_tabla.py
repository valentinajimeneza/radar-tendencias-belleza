# -*- coding: utf-8 -*-
"""
DERIVACION DE LA TABLA DE MODELADO - Proyecto de grado, micro-tendencias de belleza

Que hace
--------
Convierte las bitacoras crudas de datos/ en UNA fila por video, lista para
etiquetar y modelar:

    - la trayectoria remuestreada a horas fijas desde t0 (6h ... 14d)
    - el canal en el momento de publicar (suscriptores, tamano del catalogo)
    - la referencia del canal: mediana de vistas de sus videos anteriores
    - el multiplo = vistas a 14 dias / esa mediana
    - rasgos simples del titulo y la descripcion
    - conteos de los comentarios tempranos capturados

Por que es un paso aparte
-------------------------
Las bitacoras guardan solo valores crudos con su marca de tiempo. Todo lo de aqui
es derivado y se puede tirar: si cambia el horizonte, el vocabulario de belleza o
la forma de calcular la referencia, se cambia este script y se corre de nuevo.
No lee la API, no gasta cuota y NO escribe nada dentro de datos/.

    python derivar_tabla.py            -> derivados/tabla_modelado.csv

Decisiones que conviene tener a la vista
----------------------------------------
1. Solo entran videos con t0 limpio (censurado_izquierda = NO). Los demas no
   tienen trayectoria temprana y no sirven para entrenar.

2. Interpolacion lineal entre observaciones, con el ancla (t0, 0 vistas). NUNCA
   se extrapola: si el video aun no llega a 14 dias, vistas_336h queda vacio.
   Cada punto lleva su columna brecha_<h>: el ancho en horas del intervalo que se
   uso para interpolar. Una brecha grande (p. ej. el apagon del 22-sep) es un punto
   de mala calidad y se puede filtrar con ella.

3. La referencia del canal son los ultimos N_REFERENCIA videos del canal
   publicados ANTES que el video, cada uno leido con la edad mas cercana a 14 dias
   que haya (y al menos EDAD_MIN_REF_D). Las lecturas salen de dos fuentes: los
   videos de la propia cohorte que ya cumplieron 14 dias (lectura exacta, tienen
   prioridad) y base_videos_canal.csv. Asi la referencia no mira el futuro y se
   compara 14 dias contra ~14 dias, no contra videos de dos dias ni contra el
   acumulado de un video de un ano. La cohorte hace falta porque los canales que
   suben mucho nunca muestran un video maduro en su linea base.
   Se calcula tambien solo con los del mismo formato (short contra short, largo
   contra largo), porque mezclar los dos puede inflar o hundir el multiplo.

4. El multiplo se entrega crudo. El umbral (5x, 10x u otro) NO se decide aqui:
   se decide con el histograma del multiplo.

5. La marca es_belleza se RECALCULA con el vocabulario actual de recolector.py,
   sobre titulo, descripcion y etiquetas. Si se amplia el vocabulario, basta con
   volver a correr este script.

6. posible_pauta = SI cuando el video llega a 14 dias con al menos MIN_VISTAS_PAUTA
   vistas y menos de UMBRAL_PAUTA likes por vista. Es publicidad pagada (marcas,
   farmacias): millones de vistas sin que nadie de like. En la revision del 9-oct,
   de los 38 videos que la regla marca dentro de la hoja de etiquetado, 37 eran NO
   y 1 DUDA. Es un filtro para LIMPIAR la etiqueta, no una variable para predecir:
   usa el resultado a 14 dias, que a las 24 h no existe.

7. Senales de comentarios v1: cuantos comentarios de las primeras 24 h preguntan
   donde comprar o cuanto cuesta (compra), dicen que lo van a hacer o probar
   (intencion) o piden la receta o el tutorial (receta). Son reglas de palabras sobre
   el texto sin tildes y en minuscula; el vocabulario esta en SENALES_COMENTARIOS.
"""

import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

PROY = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(PROY, "datos")
SALIDA = os.path.join(PROY, "derivados")

sys.path.insert(0, PROY)
from recolector import tema_de  # noqa: E402  (mismo vocabulario que al recolectar)

# Horas desde t0 en las que se remuestrea la trayectoria.
HORAS = [6, 12, 24, 48, 72, 168, 336]
HORIZONTE_H = 336                   # 14 dias: donde se mide el resultado

N_REFERENCIA = 20                   # videos anteriores que forman la referencia
EDAD_MIN_REF_D = 7                  # una lectura mas joven no representa al video
MIN_REF = 5                         # menos que esto y la mediana no es confiable

UMBRAL_PAUTA = 0.002                # likes por vista a 14 d por debajo de esto...
MIN_VISTAS_PAUTA = 1000             # ...con al menos estas vistas: posible pauta

# Vocabulario de las senales de comentarios v1 (texto sin tildes y en minuscula).
SENALES_COMENTARIOS = {
    "compra": r"\bdonde\b.{0,25}\b(?:compr|consig|vend|encuentr|adquier|adquir|lo hay|la hay)"
              r"|\bcuanto (?:cuesta|vale|sale|cobr)|\bprecios?\b|\bque marca\b"
              r"|\bcomo se llama (?:el|la|ese|esa|este|esta)\b|\b(?:lo|la|los|las) venden\b",
    "intencion": r"\b(?:voy|vamos) a (?:intentar|hacer|probar|comprar|usar|preparar)"
                 r"|\b(?:lo|la|los|las) necesito\b|\bnecesito (?:eso|esto|ese|esa|uno|una)\b"
                 r"|\bquiero (?:uno|una|eso|esto|ese|esa|probar|intentar|comprar|hacer)"
                 r"|\bya (?:lo|la) (?:hice|probe|compre|prepare)|\b(?:lo|la) (?:probe|compre|prepare)\b"
                 r"|\bme lo (?:voy|hago|compro)",
    "receta": r"\breceta|\bingrediente|\bcomo se hace|\btutorial|\bpaso a paso"
              r"|\bque (?:usaste|usas|le echaste|producto|base|crema|shampoo)\b",
}


def utc(serie):
    return pd.to_datetime(serie, utc=True, format="ISO8601", errors="coerce")


def leer(nombre, **kw):
    return pd.read_csv(os.path.join(DATOS, nombre), low_memory=False, **kw)


# --- Trayectoria -----------------------------------------------------------

def interpolar(horas, valores, objetivo):
    """Valor y ancho del intervalo en cada hora objetivo. Sin extrapolar."""
    x = np.concatenate(([0.0], horas))
    y = np.concatenate(([0.0], valores))
    orden = np.argsort(x, kind="stable")
    x, y = x[orden], y[orden]
    fuera = objetivo > x[-1]
    val = np.interp(objetivo, x, y)
    der = np.clip(np.searchsorted(x, objetivo, side="left"), 0, len(x) - 1)
    izq = np.clip(der - 1, 0, len(x) - 1)
    exacto = x[der] == objetivo
    brecha = np.where(exacto, 0.0, x[der] - x[izq])
    val[fuera] = np.nan
    brecha[fuera] = np.nan
    return val, brecha


def trayectorias(obs, ids):
    obs = obs[obs.video_id.isin(ids)].copy()
    obs = obs[obs.horas_desde_publicacion > 0]
    objetivo = np.array(HORAS, dtype=float)
    filas = []
    for vid, g in obs.groupby("video_id", sort=False):
        g = g.sort_values("horas_desde_publicacion")
        fila = {"video_id": vid,
                "n_obs": len(g),
                "horas_ultima_obs": g.horas_desde_publicacion.iloc[-1],
                "horas_primera_obs": g.horas_desde_publicacion.iloc[0]}
        for col, pref in (("vistas", "vistas"), ("likes", "likes"),
                          ("comentarios", "coment")):
            s = g[["horas_desde_publicacion", col]].dropna()
            if s.empty:
                continue
            val, brecha = interpolar(s.horas_desde_publicacion.to_numpy(float),
                                     s[col].to_numpy(float), objetivo)
            for h, v in zip(HORAS, val):
                fila["%s_%dh" % (pref, h)] = v
            if col == "vistas":
                for h, b in zip(HORAS, brecha):
                    fila["brecha_%dh" % h] = b
        filas.append(fila)
    return pd.DataFrame(filas)


# --- Canal al publicar -----------------------------------------------------

def canal_al_publicar(videos, obs_can):
    """La foto del canal mas cercana a la publicacion del video."""
    obs_can = obs_can.dropna(subset=["momento"]).sort_values("momento")
    v = videos[["video_id", "canal_id", "pub"]].dropna().sort_values("pub")
    m = pd.merge_asof(v, obs_can, left_on="pub", right_on="momento",
                      by="canal_id", direction="nearest")
    m["canal_foto_dist_h"] = (m.momento - m.pub).abs().dt.total_seconds() / 3600
    return m[["video_id", "suscriptores", "suscriptores_ocultos",
              "precision_suscriptores", "videos_publicados", "vistas_totales",
              "canal_foto_dist_h"]].rename(columns={
                  "suscriptores": "canal_suscriptores",
                  "suscriptores_ocultos": "canal_suscriptores_ocultos",
                  "precision_suscriptores": "canal_precision_suscriptores",
                  "videos_publicados": "canal_videos_publicados",
                  "vistas_totales": "canal_vistas_totales"})


# --- Referencia del canal --------------------------------------------------

def pool_referencia(base):
    """Una lectura por video de la linea base: la de edad mas cercana a 14 dias."""
    base = base[base.edad_dias >= EDAD_MIN_REF_D].dropna(subset=["vistas", "pub"])
    base = base.assign(dist=(base.edad_dias - HORIZONTE_H / 24).abs())
    base = base.sort_values("dist").drop_duplicates("video_id")
    return base[["canal_id", "video_id", "pub", "es_short", "vistas", "edad_dias"]]


def referencias(videos, pool):
    por_canal = {c: g.sort_values("pub") for c, g in pool.groupby("canal_id")}
    salida = []
    for v in videos.itertuples(index=False):
        fila = {"video_id": v.video_id}
        g = por_canal.get(v.canal_id)
        if g is not None and pd.notna(v.pub):
            antes = g[(g.pub < v.pub) & (g.video_id != v.video_id)]
            for sufijo, sub in (("", antes),
                                ("_formato", antes[antes.es_short == v.es_short])):
                ult = sub.tail(N_REFERENCIA)
                fila["ref_n" + sufijo] = len(ult)
                if len(ult):
                    fila["ref_mediana" + sufijo] = ult.vistas.median()
                    fila["ref_edad_lectura_d" + sufijo] = ult.edad_dias.median()
        salida.append(fila)
    return pd.DataFrame(salida)


# --- Texto y comentarios ---------------------------------------------------

_HASHTAG = re.compile(r"#\w+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿]")


def rasgos_texto(videos):
    t = videos.titulo.fillna("").astype(str)
    d = videos.descripcion.fillna("").astype(str)
    tags = videos.tags.fillna("").astype(str)
    return pd.DataFrame({
        "video_id": videos.video_id,
        "tema_actual": [tema_de(a, b, c) for a, b, c in zip(t, d, tags)],
        "titulo_len": t.str.len(),
        "titulo_n_hashtags": t.str.count(_HASHTAG),
        "titulo_n_emojis": t.str.count(_EMOJI),
        "titulo_pregunta": t.str.contains(r"\?", regex=True).map({True: "SI", False: "NO"}),
        "descripcion_len": d.str.len(),
        "descripcion_n_hashtags": d.str.count(_HASHTAG),
    })


def sin_tildes(s):
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def rasgos_comentarios(ids):
    """Conteos de lo CAPTURADO. Ojo: la captura tiene tope de paginas por video,
    asi que esto no es el total real; el total real es coment_<h>h."""
    c = leer("comentarios.csv", usecols=["video_id", "es_respuesta", "autor_canal_id",
                                         "texto", "horas_video_al_comentar"])
    c = c[c.video_id.isin(ids)]
    salida = pd.DataFrame({"video_id": list(ids)}).set_index("video_id")
    for h in (6, 24, 72):
        sub = c[c.horas_video_al_comentar <= h]
        g = sub.groupby("video_id")
        salida["comcapt_%dh" % h] = g.size()
        salida["comcapt_autores_%dh" % h] = g.autor_canal_id.nunique()
    sub = c[(c.horas_video_al_comentar <= 24) & (c.es_respuesta == "NO")]
    salida["comcapt_len_media_24h"] = sub.assign(
        n=sub.texto.fillna("").astype(str).str.len()).groupby("video_id").n.mean()
    sub = c[c.horas_video_al_comentar <= 24]
    texto = sub.texto.fillna("").astype(str).map(sin_tildes)
    for nombre, patron in SENALES_COMENTARIOS.items():
        salida["comcapt_%s_24h" % nombre] = (sub[texto.str.contains(patron, regex=True)]
                                             .groupby("video_id").size())
    cols = [x for x in salida.columns if x.startswith("comcapt_") and "len" not in x]
    salida[cols] = salida[cols].fillna(0).astype(int)
    return salida.reset_index()


# --- Principal -------------------------------------------------------------

def main():
    ahora = pd.Timestamp.now(tz="UTC")
    print("leyendo registro...")
    reg = leer("registro_videos.csv")
    reg["pub"] = utc(reg.publicado_utc)
    vids = reg[reg.censurado_izquierda == "NO"].copy()
    ids = set(vids.video_id)
    print("   %d videos con t0 limpio de %d registrados" % (len(vids), len(reg)))

    print("remuestreando trayectorias...")
    tray = trayectorias(leer("obs_videos.csv"), ids)

    print("canal al publicar...")
    oc = leer("obs_canales.csv")
    oc["momento"] = utc(oc.momento_utc)
    can = canal_al_publicar(vids, oc.drop(columns=["momento_utc"]))

    print("referencia de cada canal...")
    base = leer("base_videos_canal.csv")
    base["pub"] = utc(base.publicado_utc)
    # Los videos de la propia cohorte que ya cumplieron 14 dias son la mejor
    # referencia posible (lectura exacta a 14d). Sin ellos, los canales que suben
    # 20 videos en menos de una semana nunca tendrian referencia: su linea base
    # solo trae videos de pocos dias.
    propios = (vids[["video_id", "canal_id", "pub", "es_short"]]
               .merge(tray[["video_id", "vistas_%dh" % HORIZONTE_H]], on="video_id")
               .rename(columns={"vistas_%dh" % HORIZONTE_H: "vistas"})
               .dropna(subset=["vistas"])
               .assign(edad_dias=HORIZONTE_H / 24))
    ref = referencias(vids[["video_id", "canal_id", "pub", "es_short"]],
                      pool_referencia(pd.concat([propios, base], ignore_index=True)))

    print("texto y comentarios tempranos...")
    txt = rasgos_texto(vids)
    com = rasgos_comentarios(ids)

    cols_reg = ["video_id", "canal_id", "canal", "handle", "publicado_utc",
                "duracion_seg", "es_short", "categoria_id", "idioma_default",
                "idioma_audio", "origen", "estado", "es_belleza", "tema",
                "edad_primera_obs_h", "titulo"]
    t = (vids[cols_reg + ["pub"]]
         .merge(tray, on="video_id", how="left")
         .merge(can, on="video_id", how="left")
         .merge(ref, on="video_id", how="left")
         .merge(txt, on="video_id", how="left")
         .merge(com, on="video_id", how="left"))
    # Alcance geografico: la marca del creador (SI / DUDOSO / NO), que ya trae
    # aplicada la revision manual de Valen si existe.
    rc = leer("registro_canales.csv", usecols=["canal_id", "pais_declarado",
                                               "colombia", "colombia_manual"])
    t = t.merge(rc.rename(columns={"pais_declarado": "canal_pais_declarado",
                                   "colombia": "canal_colombia",
                                   "colombia_manual": "canal_colombia_revisado"}),
                on="canal_id", how="left")
    t["canal_colombia"] = t.canal_colombia.fillna("DUDOSO")
    t = t.rename(columns={"es_belleza": "es_belleza_al_recolectar",
                          "tema": "tema_al_recolectar"})
    t["es_belleza"] = np.where(t.tema_actual.fillna("") != "", "SI", "NO")
    t["hora_pub_local"] = (t.pub - pd.Timedelta(hours=5)).dt.hour
    t["dia_semana_pub"] = (t.pub - pd.Timedelta(hours=5)).dt.dayofweek
    t["edad_hoy_d"] = ((ahora - t.pub).dt.total_seconds() / 86400).round(2)

    # El resultado. Crudo: el umbral se decide aparte, con el histograma.
    for suf in ("", "_formato"):
        ok = (t["ref_n" + suf] >= MIN_REF) & (t["ref_mediana" + suf] > 0)
        t["multiplo" + suf] = np.where(ok, t["vistas_%dh" % HORIZONTE_H]
                                       / t["ref_mediana" + suf], np.nan)
    t["etiquetable"] = np.where(t.multiplo.notna(), "SI", "NO")
    v14, l14 = t["vistas_%dh" % HORIZONTE_H], t["likes_%dh" % HORIZONTE_H]
    t["likes_por_vista_14d"] = (l14 / v14.where(v14 > 0)).round(5)
    t["posible_pauta"] = np.select(
        [v14.isna() | l14.isna(), (v14 >= MIN_VISTAS_PAUTA) & (t.likes_por_vista_14d < UMBRAL_PAUTA)],
        ["", "SI"], "NO")
    t = t.drop(columns=["pub"])

    os.makedirs(SALIDA, exist_ok=True)
    ruta = os.path.join(SALIDA, "tabla_modelado.csv")
    t.to_csv(ruta, index=False, encoding="utf-8-sig")

    # Resumen
    e = t[t.etiquetable == "SI"]
    print("\n" + "=" * 74)
    print("TABLA: %d videos, %d columnas -> %s" % (len(t), t.shape[1],
                                                    os.path.relpath(ruta, PROY)))
    print("con 14 dias observados : %d" % t["vistas_%dh" % HORIZONTE_H].notna().sum())
    print("etiquetables           : %d (%d de belleza)"
          % (len(e), (e.es_belleza == "SI").sum()))
    if len(e):
        q = e.multiplo.quantile([.5, .75, .9, .95, .99]).round(2).tolist()
        print("multiplo p50/p75/p90/p95/p99: %s" % q)
        for nombre, sub in (("todos", e), ("belleza", e[e.es_belleza == "SI"]),
                            ("shorts", e[e.es_short == "SI"]),
                            ("largos", e[e.es_short == "NO"])):
            if len(sub):
                print("   %-8s n=%5d  >=5x %5.1f%%  >=10x %5.1f%%   (mismo formato: %5.1f%% / %5.1f%%)"
                      % (nombre, len(sub), 100 * (sub.multiplo >= 5).mean(),
                         100 * (sub.multiplo >= 10).mean(),
                         100 * (sub.multiplo_formato >= 5).mean(),
                         100 * (sub.multiplo_formato >= 10).mean()))
    print("por creador colombiano (etiquetables): %s"
          % e.canal_colombia.value_counts().to_dict())
    print("posible pauta (etiquetables): %d" % (e.posible_pauta == "SI").sum())
    print("con senal de comentarios a 24 h: %s" % {
        k: int((t["comcapt_%s_24h" % k] > 0).sum()) for k in SENALES_COMENTARIOS})
    b = t["brecha_%dh" % HORIZONTE_H]
    print("brecha a 14d: mediana %.1f h | >24 h en %d videos"
          % (b.median(), (b > 24).sum()))
    print("=" * 74)


if __name__ == "__main__":
    main()
