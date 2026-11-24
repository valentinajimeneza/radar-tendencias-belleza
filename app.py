# -*- coding: utf-8 -*-
"""
Radar de tendencias de belleza — prototipo funcional del modelo (objetivo específico 5).

Pregunta de negocio que responde:
    De los videos de belleza publicados ayer por creadoras colombianas, ¿cuáles debería revisar hoy
    mi equipo porque pueden convertirse en tendencia (algo que la gente quiere hacer o comprar)?

Ejecutar:  streamlit run app.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import tendencias as T  # noqa: E402
DATOS = os.path.join(AQUI, "datos_app")
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]

st.set_page_config(page_title="Radar de tendencias de belleza", page_icon="💄", layout="wide")

# Publicada en un servidor: RADAR_CLAVE pide una clave de acceso y RADAR_ANONIMO=1 oculta siempre los nombres.
CLAVE = os.environ.get("RADAR_CLAVE", "")
if CLAVE and not st.session_state.get("acceso"):
    st.title("💄 Radar de tendencias de belleza")
    st.caption("Prototipo del trabajo de grado. Acceso restringido.")
    intento = st.text_input("Clave de acceso", type="password")
    if intento == CLAVE:
        st.session_state["acceso"] = True
        st.rerun()
    elif intento:
        st.error("Clave incorrecta.")
    st.stop()
FORZAR_ANONIMO = os.environ.get("RADAR_ANONIMO") == "1"


@st.cache_resource
def cargar_modelo():
    return joblib.load(os.path.join(DATOS, "modelos.joblib"))


@st.cache_data
def cargar_videos():
    v = pd.read_csv(os.path.join(DATOS, "videos.csv"), dtype={"fecha": str, "tendencia": str, "se_disparo": str})
    for c in ("tendencia", "se_disparo", "razones", "temas"):
        v[c] = v[c].fillna("")
    return v


@st.cache_data
def cargar_temas():
    return pd.read_csv(os.path.join(DATOS, "temas.csv")), pd.read_csv(os.path.join(DATOS, "temas_ventanas.csv"))


M = cargar_modelo()
videos = cargar_videos()
qp = st.query_params  # ?fecha=AAAA-MM-DD abre ese día · ?anonimo=1 oculta los nombres de las creadoras

with st.sidebar:
    if FORZAR_ANONIMO:
        anonimo = True
        st.caption("Los nombres de las creadoras están ocultos.")
    else:
        anonimo = st.toggle("Ocultar nombres de las creadoras", value=qp.get("anonimo") == "1",
                            help="Para mostrar la herramienta sin identificar a ninguna creadora.")
if anonimo:
    orden = {c: i + 1 for i, c in enumerate(videos.canal_id.drop_duplicates())}
    videos = videos.assign(creadora=videos.canal_id.map(lambda c: "Creadora %d" % orden[c]))


def fecha_larga(f):
    d = pd.Timestamp(f)
    return "%s %d de %s" % (DIAS[d.dayofweek], d.day, MESES[d.month - 1])


def percentil(puntaje, pregunta):
    """Qué parte de los videos de un día típico queda por debajo de este puntaje (0 a 100)."""
    ref = M["referencia"][pregunta]
    return 100.0 * np.searchsorted(ref, puntaje, side="right") / len(ref)


def prioridad(pct):
    return "Alta" if pct >= 90 else ("Media" if pct >= 75 else "Baja")


def resultado(f):
    if f["tendencia"] == "SI":
        return "✅ Fue tendencia"
    if f["se_disparo"] == "PENDIENTE":
        return "⏳ Aún no cumple 14 días"
    if f["tendencia"] == "DUDA":
        return "❔ Caso dudoso (sin etiqueta)"
    if f["se_disparo"] == "SI":
        return "📈 Se disparó, pero no fue tendencia" if f["tendencia"] == "NO" else "📈 Se disparó"
    return "— No se disparó"


def segundo_dia(f):
    if pd.isna(f["vistas_48h"]) or not f["vistas_24h"]:
        return "Sin lectura a 48 h"
    crec = f["vistas_48h"] / f["vistas_24h"] - 1
    return ("Siguió creciendo (+%d %%)" % round(100 * crec)) if crec >= 0.25 else ("Se frenó (+%d %%)" % round(100 * crec))


# ------------------------------------------------------------------ encabezado
st.title("💄 Radar de tendencias de belleza")
st.markdown(
    "**La pregunta de negocio:** de los videos de belleza que publicaron ayer las creadoras colombianas en YouTube, "
    "**¿cuáles debería revisar hoy mi equipo porque pueden convertirse en tendencia**, es decir, en algo que la gente "
    "quiere hacer o comprar?")
st.caption("Pensado para un equipo de mercadeo o de innovación de una marca de belleza que quiere enterarse temprano "
           "de qué está pegando, sin revisar cientos de videos al día. El modelo mira solo lo que se sabe en las primeras "
           "24 horas de cada video.")

with st.sidebar:
    st.header("Cómo leer esta herramienta")
    st.markdown(
        "- **Arranque:** vistas del primer día frente a lo que normalmente logra *esa* creadora. 3× quiere decir "
        "el triple de lo normal.\n"
        "- **Puntaje relativo (0 a 100):** en qué lugar quedaría el video entre los de un día típico. "
        "**Ordena; no es una probabilidad.**\n"
        "- **La lista** es el 10 % de los videos del día con mayor puntaje.\n"
        "- **Se disparó:** a los 14 días tuvo 5 veces o más lo normal de la creadora.\n"
        "- **Tendencia:** además, muestra algo que la gente quiere hacer o comprar.")
    st.divider()
    nuevos = videos[videos.fuente == "nuevo"]
    st.markdown("**Datos**")
    st.markdown("- Prueba del modelo: 2 al 20 de octubre de 2026 (lista calculada sin conocer el resultado).")
    if len(nuevos):
        st.markdown("- Videos posteriores: hasta el %s." % fecha_larga(nuevos.fecha.max()))
    st.markdown("- El modelo de la prueba aprendió hasta el 2 de octubre; el que puntúa videos nuevos, hasta el 20.")

tab_lista, tab_video, tab_temas, tab_conf = st.tabs(
    ["📋 Lista del día", "🔎 Evaluar un video", "🧭 Temas", "📏 Qué tan confiable es"])

# ------------------------------------------------------------------ 1. lista del día
with tab_lista:
    fechas = sorted(videos.fecha.unique(), reverse=True)
    c1, c2 = st.columns([2, 3])
    with c1:
        etiquetas = [fecha_larga(f) for f in fechas]
        # Por defecto, el día más reciente con datos completos (el último suele estar a medias)
        por_dia = videos.groupby("fecha").size()
        completo = next((i for i, f in enumerate(fechas) if por_dia[f] >= 0.5 * por_dia.median()), 0)
        if qp.get("fecha") in fechas:
            completo = fechas.index(qp.get("fecha"))
        fecha = fechas[etiquetas.index(st.selectbox(
            "Videos publicados el", etiquetas, index=completo,
            help="La lista se arma al día siguiente, cuando cada video cumple 24 horas."))]
    dia = videos[videos.fecha == fecha].copy()
    dia["pct"] = percentil(dia.punt_tendencia.values, "tendencia")
    lista = dia[dia.en_lista == "SI"].sort_values("puesto_dia")
    hay_resultado = (dia.se_disparo != "PENDIENTE").all()
    origen = "periodo de prueba" if (dia.fuente == "prueba").all() else "videos posteriores a la prueba"
    with c2:
        st.info("**%d videos** de belleza en el radar ese día → **revise estos %d** (%s)." % (len(dia), len(lista), origen))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Videos en el radar", len(dia))
    k2.metric("En la lista", len(lista))
    if hay_resultado:
        tend_dia = (dia.tendencia == "SI").sum()
        if (dia.fuente == "prueba").all():
            k3.metric("De la lista, fueron tendencia", "%d de %d" % ((lista.tendencia == "SI").sum(), len(lista)))
            k4.metric("Tendencias del día que atrapó", "%d de %d" % ((lista.tendencia == "SI").sum(), tend_dia) if tend_dia else "No hubo")
        else:
            k3.metric("De la lista, se dispararon", "%d de %d" % ((lista.se_disparo == "SI").sum(), len(lista)))
            k4.metric("Disparos del día que atrapó", "%d de %d" % ((lista.se_disparo == "SI").sum(), (dia.se_disparo == "SI").sum()))
    else:
        k3.metric("Resultado", "Pendiente")
        k4.metric("Se conoce a los", "14 días")

    def tabla(d):
        t = pd.DataFrame({
            "Puesto": d.puesto_dia, "Video": d.titulo, "Ver": d.enlace, "Creadora": d.creadora, "Tema": d.temas,
            "Arranque (× lo normal)": d.arranque, "Likes por 100 vistas": d.likes_x100,
            "Comentarios 24 h": d.comentarios_24h.astype(int), "Puntaje relativo": d.pct.round(0),
            "Por qué está aquí": d.razones, "Segundo día": d.apply(segundo_dia, axis=1),
            "¿Qué pasó?": d.apply(resultado, axis=1)})
        return st.dataframe(t, hide_index=True, use_container_width=True, column_config={
            "Ver": st.column_config.LinkColumn("Ver", display_text="▶ abrir"),
            "Video": st.column_config.TextColumn(width="large"),
            "Por qué está aquí": st.column_config.TextColumn(width="large"),
            "Puntaje relativo": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Arranque (× lo normal)": st.column_config.NumberColumn(format="%.1f×")})

    def tarjeta(f):
        with st.container(border=True):
            izq, centro, der = st.columns([5, 4, 3])
            with izq:
                st.markdown("**%d.** [%s](%s)" % (f.puesto_dia, f.titulo.replace("[", "(").replace("]", ")"), f.enlace))
                st.caption("%s · %s · %s" % (f.creadora, f.temas or "sin tema detectado", f.pais))
            with centro:
                st.markdown("\n".join("- " + r for r in f.razones.split(" · ") if r) or "- Puntaje alto en el conjunto de señales")
            with der:
                st.markdown("**Puntaje %d/100** · arranque %s×" % (round(f.pct), T.dec(f.arranque)))
                st.caption("Segundo día: " + segundo_dia(f))
                st.markdown(resultado(f))

    st.subheader("Videos para revisar hoy")
    for _, f in lista.iterrows():
        tarjeta(f)
    st.markdown(
        "**Qué hacer con esta lista**\n"
        "1. Abra los videos en orden. Quédese con los que muestran algo que se pueda **hacer o comprar** (un peinado, "
        "un producto, una receta, una rutina): eso es lo que vuelve tendencia a un video.\n"
        "2. Lea los comentarios para confirmar: si preguntan *¿dónde lo compro?* o dicen *lo voy a intentar*, el video "
        "invita a hacer o comprar algo. Sirven para decidir, no para anticipar: a las 24 horas la mitad de los videos "
        "aún no tiene comentarios.\n"
        "3. **Confirme mañana** (a las 48 horas) cuáles siguieron creciendo antes de invertir: contactar a la creadora, "
        "pautar o pensar en producto. Para entonces una tendencia típica lleva la mitad de su alcance; hoy lleva un tercio.")
    st.caption("En promedio, 1 de cada 4 videos de la lista es tendencia. La lista existe para reducir cuánto hay que "
               "revisar, no para reemplazar el criterio de la persona.")
    with st.expander("Ver todos los videos de ese día (%d)" % len(dia)):
        tabla(dia.sort_values("puesto_dia"))

# ------------------------------------------------------------------ 2. evaluar un video
with tab_video:
    st.markdown("¿Vio un video que le llamó la atención? Ingrese lo que se sabe de él a las 24 horas y vea en qué "
                "lugar quedaría frente a los videos de un día típico.")
    med = M["medianas"]
    with st.form("video"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**El video**")
            titulo = st.text_input("Título", "Peinado fácil para el colegio en 2 minutos 💖 #peinados #peinadosfaciles")
            clave_tema = {v: k for k, v in T.NOMBRE_TEMA.items()}
            temas = [clave_tema[n] for n in st.multiselect("Tema", list(clave_tema), default=["Cabello"])]
            es_short = st.radio("Formato", ["Short", "Video largo"], horizontal=True) == "Short"
            duracion = st.number_input("Duración (segundos)", 5, 3600, 45)
            hora = st.slider("Hora de publicación (Colombia)", 0, 23, 18)
            nombres_dia = [d.capitalize() for d in DIAS]
            dia_sem = nombres_dia.index(st.selectbox("Día de publicación", nombres_dia, index=2))
        with b:
            st.markdown("**Primeras 24 horas**")
            v24 = st.number_input("Vistas a las 24 horas", 1, 50_000_000, 12_000, step=500)
            v12 = st.number_input("Vistas a las 12 horas (si se sabe)", 0, 50_000_000, int(v24 * med["ritmo_12h"]), step=500)
            likes = st.number_input("Likes", 0, 5_000_000, 600, step=50)
            coment = st.number_input("Comentarios", 0, 1_000_000, 25, step=5)
            personas = st.number_input("Personas distintas comentando", 0, 1_000_000, 20, step=5)
            compra = st.number_input("Comentarios que preguntan dónde comprar", 0, 10_000, 1)
            intencion = st.number_input("Comentarios que dicen «lo voy a intentar»", 0, 10_000, 1)
            receta = st.number_input("Comentarios que piden la receta o los pasos", 0, 10_000, 0)
        with c:
            st.markdown("**La creadora**")
            normal = st.number_input("Vistas que suelen tener sus videos (a 14 días)", 1, 50_000_000, 3_000, step=500,
                                     help="La mediana de sus últimos videos. Es la referencia del arranque.")
            seguidores = st.number_input("Seguidores", 0, 100_000_000, 40_000, step=1000)
        enviar = st.form_submit_button("Evaluar el video", type="primary")

    if enviar:
        fila = {"vistas_24h": v24, "vistas_12h": v12 if v12 > 0 else v24 * med["ritmo_12h"], "ref_modelo": normal,
                "likes_24h": likes, "coment_24h": coment, "comcapt_autores_24h": personas,
                "canal_suscriptores": seguidores, "es_short": "SI" if es_short else "NO",
                "comcapt_compra_24h": compra, "comcapt_intencion_24h": intencion, "comcapt_receta_24h": receta,
                "comcapt_len_media_24h": med["comcapt_len_media_24h"], "tema_actual": "+".join(temas),
                "duracion_seg": duracion, "descripcion_len": med["descripcion_len"], "hora_pub_local": hora,
                "dia_semana_pub": dia_sem}
        fila.update(T.rasgos_titulo(titulo))
        x = pd.DataFrame([fila])
        X = T.senales(x, med)
        p_t = float(M["produccion"]["tendencia"].puntaje(X)[0])
        p_d = float(M["produccion"]["disparo"].puntaje(X)[0])
        pct_t, pct_d = percentil(p_t, "tendencia"), percentil(p_d, "disparo")
        r1, r2 = st.columns(2)
        r1.metric("Potencial de tendencia (puntaje relativo)", "%d / 100" % round(pct_t), prioridad(pct_t))
        r2.metric("Potencial de dispararse (puntaje relativo)", "%d / 100" % round(pct_d), prioridad(pct_d))
        if pct_t >= 90:
            st.success("**Entraría a la lista del día.** Vale la pena revisarlo hoy y confirmar mañana si sigue creciendo.")
        elif pct_t >= 75:
            st.warning("**Quedaría cerca de la lista.** Si el tema le interesa a la marca, revíselo a las 48 horas.")
        else:
            st.info("**No entraría a la lista.** Con lo que se sabe a las 24 horas no se destaca frente a los demás.")
        motivos = T.razones(x.iloc[0], M["cortes"])
        if motivos:
            st.markdown("**Lo que más pesa en este video:** " + " · ".join(motivos) + ".")
        st.caption("El puntaje ordena videos; no es una probabilidad. Un video puede arrancar flojo y crecer después: "
                   "esas tendencias lentas son las que más se le escapan al modelo.")

# ------------------------------------------------------------------ 3. temas
with tab_temas:
    resumen, ventanas = cargar_temas()
    st.markdown("¿De qué hablan los videos que se disparan? Para 24 temas se cuenta cuántas creadoras distintas tuvieron un "
                "video del tema que se disparó y si el tema se dispara más que el promedio. **Es una descripción de lo que "
                "ya pasó (6 de septiembre a 20 de octubre), no una predicción.**")
    t = resumen.rename(columns={"tema": "Tema", "videos": "Videos", "creadoras": "Creadoras",
                                "creadoras_que_despegan": "Creadoras con un video disparado",
                                "lift_despegue": "Se dispara (× el promedio)", "tendencias": "Tendencias"})
    t = t[["Tema", "Videos", "Creadoras", "Creadoras con un video disparado", "Tendencias", "Se dispara (× el promedio)"]]
    st.dataframe(t.sort_values("Se dispara (× el promedio)", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"Se dispara (× el promedio)": st.column_config.ProgressColumn(min_value=0, max_value=float(t["Se dispara (× el promedio)"].max()), format="%.1f×")})
    st.markdown("**Lectura para la marca:** accesorios para el cabello y peinados fáciles se disparan bastante más que el "
                "promedio; perfumes tiene muchísimos videos pero rinde por debajo; el maquillaje de Halloween se dispara en "
                "octubre, pero casi nunca es algo que la gente quiera replicar. Mucho volumen no es lo mismo que tendencia.")
    recientes = videos[(videos.en_lista == "SI")]
    ult = sorted(recientes.fecha.unique())[-7:]
    rec = recientes[recientes.fecha.isin(ult)]
    if len(rec):
        conteo = (rec.temas.str.split(", ").explode().replace("", np.nan).dropna().value_counts()
                  .rename_axis("Tema").reset_index(name="Videos en la lista"))
        st.markdown("**Temas en la lista de los últimos 7 días con datos** (%s a %s)" % (fecha_larga(ult[0]), fecha_larga(ult[-1])))
        st.bar_chart(conteo, x="Tema", y="Videos en la lista", horizontal=True)

# ------------------------------------------------------------------ 4. confiabilidad
with tab_conf:
    st.markdown("### Qué tan confiable es")
    st.markdown(
        "El modelo se eligió con los videos del 6 de septiembre al 2 de octubre de 2026 y se calificó **una sola vez** con "
        "los del 2 al 20 de octubre, sin haberlos visto antes. Las listas de esas fechas en la pestaña anterior son las que "
        "habría recibido el equipo cada día.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Tendencias atrapadas por la lista", "56 de 62")
    c1.caption("El 90 % de las tendencias del periodo de prueba.")
    c2.metric("Videos de la lista que son tendencia", "1 de cada 4")
    c2.caption("Los otros 3 son falsas alarmas: hay que revisarlos para descartarlos.")
    c3.metric("Precisión promedio: modelo frente a regla simple", "0,54 vs 0,12")
    c3.caption("Con la pregunta «se disparó»: 0,66 frente a 0,55.")
    st.markdown(
        "**Dónde funciona bien:** creadoras que ya habían tenido tendencias y videos de cabello. Los 10 primeros de la "
        "prueba fueron tendencia en 9 casos.\n\n"
        "**Dónde hay que tener cuidado:**\n"
        "- **El puntaje ordena, no promete.** Videos con puntaje alto fueron tendencia menos de la mitad de las veces.\n"
        "- **Una parte de lo que sabe es a quién vigilar.** Seguir a las creadoras que ya pegaron, sin modelo, logra 0,43; "
        "el modelo, 0,54.\n"
        "- **Creadoras nuevas:** casi no hay evidencia de que las descubra.\n"
        "- **Tendencias lentas:** las que arrancan flojo y crecen después se le escapan; por eso la revisión a las 48 horas.\n"
        "- **Falsas alarmas típicas:** videos con buen primer día que se frenan, reinados, publicidad y videos que no son "
        "de belleza.\n"
        "- **La etiqueta de tendencia** la propuso una IA siguiendo una guía de criterios y está en validación manual.")
    nuevos = videos[(videos.fuente == "nuevo") & (videos.se_disparo.isin(["SI", "NO"]))]
    if len(nuevos) and (nuevos.se_disparo == "SI").any():
        lista_n = nuevos[nuevos.en_lista == "SI"]
        st.markdown("### Seguimiento después de la prueba")
        st.markdown(
            "Videos publicados después del 20 de octubre que ya cumplieron 14 días (%s a %s): **%d videos, %d se "
            "dispararon**. Las listas diarias tuvieron %d videos, de los cuales **%d se dispararon** (%d %%), frente al %d %% "
            "del total." % (fecha_larga(nuevos.fecha.min()), fecha_larga(nuevos.fecha.max()), len(nuevos),
                            (nuevos.se_disparo == "SI").sum(), len(lista_n), (lista_n.se_disparo == "SI").sum(),
                            round(100 * (lista_n.se_disparo == "SI").mean()), round(100 * (nuevos.se_disparo == "SI").mean())))
    st.caption("Prototipo del trabajo de grado «Anticipación de micro-tendencias de belleza en Colombia» · Maestría en "
               "Ciencia de Datos, UPB. Datos públicos de YouTube Data API v3.")
