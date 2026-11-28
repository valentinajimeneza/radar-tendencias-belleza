# -*- coding: utf-8 -*-
"""
RECOLECTOR DE COHORTE - Proyecto de grado, micro-tendencias de belleza en Colombia

Que hace y por que reemplaza al panel anterior
----------------------------------------------
El panel viejo (panel_diario.py) fotografiaba los ultimos 20 videos de cada canal,
sin importar su edad. El resultado medido el 3 de septiembre: la mediana de edad de
los 2.100 videos seguidos era de 20 dias, el percentil 90 iba en 119 dias, y la
mediana de crecimiento era 0 vistas/hora. Tres de cada cuatro videos eran catalogo
muerto que se volvia a leer todos los dias sin aportar una observacion util.

Peor aun para el modelo: un video capturado a los 20 dias de publicado ya perdio su
trayectoria temprana, que es justamente la variable predictora de la tesis. Eso es
censura por izquierda y no se puede reparar despues.

Este recolector arregla las dos cosas con una regla de ingreso:

    un video entra a la COHORTE solo si se le ve con menos de EDAD_MAX_INGRESO_H
    horas de publicado.

Asi todo video del dataset tiene t0 conocido y trayectoria completa desde el
principio.

Los tres carriles
-----------------
A) COHORTE. En CADA corrida (completa y rapida) se revisan las subidas recientes
   de los canales seguidos y entran los videos frescos. Este carril produce los
   NEGATIVOS, que son los que hacen posible entrenar: sin videos que se veian
   parecidos a las 24 horas y NO despegaron, no hay nada que aprender.

   Hasta el 23-sep-2026 este carril corria SOLO en la completa de las 07:00, y de
   ahi salia el peor defecto del dataset: conociamos cada video con una mediana de
   22,5 h de publicado, y solo el 12,6% se veia por primera vez antes de las 6 h
   (medido sobre los 825 etiquetables colombianos). La trayectoria temprana de los
   otros quedaba RECONSTRUIDA por interpolacion, que es censura por izquierda
   disfrazada: en vivo, a las 6 h, ese numero no existe. Corriendolo en las cuatro
   corridas la primera lectura baja a ~3 h de mediana. Cuesta 1 unidad por canal
   seguido (~330 con el filtro Colombia) y la cuota estaba al 52-58%.

B) DESCUBRIMIENTO. Los mas vistos del dia, por dos fuentes:
     - videos.list(chart=mostPopular) por categoria y region CO: es la lista real
       de tendencias de YouTube y cuesta 1 unidad.
     - search.list(order=viewCount) con publishedAfter de los ultimos dias.
       El publishedAfter es obligatorio: sin el, "los mas vistos" es una lista
       casi estatica de exitos historicos que ya no van a volver a viralizarse.
   Lo que este carril aporta no son solo videos: son CANALES que no estaban en el
   radar. Todo canal nuevo que aparezca aqui pasa automaticamente al carril A.

C) ALTA FRECUENCIA. Los videos con menos de EDAD_CALIENTE_H horas se re-observan
   cada pocas horas (modo --rapido). La viralidad en Shorts pasa en horas; con
   foto diaria la senal temprana llega borrosa. Cuesta ~6 unidades por pasada.

Sobre la cuota (esto estaba mal en el proyecto)
-----------------------------------------------
La YouTube Data API v3 NO tiene dos presupuestos. Es una sola bolsa de 10.000
unidades al dia, y search.list cuesta 100 unidades por llamada, no 1. Coincide
numericamente con "100 busquedas al dia" (100 x 100 = 10.000), por eso paso
desapercibido, pero no son independientes.

Lo que si es barato: videos.list cuesta 1 unidad por lote de 50 IDs. Seguir 5.000
videos simultaneos cuesta 100 unidades. La cuota NO es la restriccion sobre cuantos
videos se pueden seguir a la vez; la restriccion es de diseno de cohorte.

Este script lleva su propia contabilidad en datos/bitacora_cuota.csv y se detiene
solo antes de pasarse del presupuesto.

Los archivos que produce (todos dentro de datos/)
-------------------------------------------------
Registros maestros (se reescriben en cada corrida, una fila por entidad):
    registro_videos.csv      un video por fila: t0, como entro, estado, censura
    registro_canales.csv     un canal por fila: origen, si esta en cohorte
    estado_comentarios.csv   ultimo conteo de likes visto por comentario

Bitacoras append-only (nunca se reescriben, son la materia prima):
    obs_videos.csv           contadores crudos por video y por momento
    obs_canales.csv          contadores crudos por canal y por momento
    comentarios.csv          un comentario por fila, la primera vez que se ve
    obs_comentarios.csv      likes/respuestas por comentario, solo cuando cambian
    cambios_metadatos.csv    ediciones de titulo, descripcion o tags
    bitacora_cuota.csv       cada llamada a la API con su costo

Las bitacoras guardan SOLO valores crudos con su marca de tiempo. Nada derivado:
ni deltas, ni velocidades, ni etiquetas. Todo eso se recalcula despues a partir de
esto. Es lo que evita que el dataset se degrade cuando cambien los criterios: si
manana el horizonte de etiqueta pasa de 14 a 21 dias, se recalcula; si estuviera
precocinado en el archivo, habria que volver a recolectar y eso es imposible.

Uso
---
    .venv\\Scripts\\python.exe recolector.py              corrida completa (1 vez al dia)
    .venv\\Scripts\\python.exe recolector.py --rapido     solo videos calientes (cada 6 h)
    .venv\\Scripts\\python.exe recolector.py --profundo   pagina comentarios a fondo (1 vez/semana)

Opciones: --sin-comentarios, --sin-descubrimiento, --presupuesto N
"""
import os
import io
import sys
import re
import csv
import json
import time
import math
import hashlib
import argparse
import collections
from datetime import datetime, timezone, timedelta

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import pandas as pd

# La consola de Windows usa cp1252 y muchos titulos de YouTube traen emojis.
# Sin esto, imprimir un titulo con emoji rompe el script DESPUES de haber
# guardado los datos, y parece un fallo cuando en realidad ya estaban en disco.
try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except AttributeError:
    pass


# ===========================================================================
# CONFIGURACION
# ===========================================================================

PROY = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(PROY, "datos")

# --- Reglas de cohorte -----------------------------------------------------

# Edad maxima al momento de VERLO por primera vez para que un video entre a la
# cohorte de entrenamiento. Es la regla que garantiza t0 conocido.
EDAD_MAX_INGRESO_H = 72

# Un video visto por primera vez mas viejo que eso NO se descarta: se guarda con
# censurado_izquierda = SI. Sirve para descriptivos, para descubrir canales y como
# caso de estudio, pero no debe entrar al entrenamiento.
EDAD_MAX_REGISTRO_H = 24 * 45

# "Caliente" = ventana de alta frecuencia. Estos son los que se re-observan en el
# modo --rapido y los que tienen prioridad para captura de comentarios.
EDAD_CALIENTE_H = 72

# Horizonte de etiqueta: a los cuantos dias de publicado se mide el resultado.
# El seguimiento continua unos dias mas para no cortar justo en el borde.
HORIZONTE_ETIQUETA_D = 14
HORIZONTE_SEGUIMIENTO_D = 21

# Un video se cierra cuando paso el horizonte Y ya se apago. "Apagado" =
# OBS_APAGADO observaciones seguidas creciendo menos que esta fraccion de su
# propio pico. Si sigue acelerando se queda, sin importar la edad: un segundo
# aire tardio es justamente el fenomeno que interesa detectar.
FRACCION_PICO_APAGADO = 0.05
OBS_APAGADO = 3

# Techo de seguridad de videos activos. No lo impone la API: observar 30.000
# videos cuesta 600 unidades de las 10.000. El techo existe solo para que la
# corrida diaria no se descontrole sola.
#
# Dimensionado con el flujo MEDIDO el 7 de septiembre: los canales publican 1,51
# videos por dia cada uno (el panel viejo decia 0,67 porque solo guardaba las
# ultimas 20 subidas y truncaba a los que publican mucho). Con 800 canales son
# ~1.200 videos al dia, que a 21 dias de seguimiento son ~25.000 activos.
MAX_ACTIVOS = 30000

# --- Canales ---------------------------------------------------------------

MAX_CANALES_COHORTE = 800      # 1 unidad por canal y por corrida (son 4 al dia)

# Canales que la busqueda trajo pero NO son de belleza.
EXCLUIR_HANDLES = {
    "@revista_semana", "@gustavopetrofans", "@metrocolombia_", "@qualasa",
}

# --- Filtro de tema --------------------------------------------------------
#
# LA UNIDAD DE OBSERVACION ES EL VIDEO, NO EL CREADOR.
#
# Costo dos intentos llegar a esto y conviene dejar escrito el porque.
#
# Primer intento (manana del 7-sep): los creadores se elegian por "pais
# declarado = CO" y se seguian TODOS sus videos. El pais no es un criterio de
# tema: entraron Noticias RCN, LA FM Colombia y El Espectador, y solo un tercio
# del corpus era de belleza.
#
# Segundo intento (tarde del 7-sep): se filtro por CREADOR de belleza. Mejor,
# pero seguia mal planteado, y los datos lo mostraron: de los videos publicados
# por creadoras de belleza confirmadas, el 26% no tenia nada que ver con
# belleza. Bromas a la novia, un vlog buscando apartamento en Corea, receta de
# pan de mantequilla, un domino gigante de palitos. Un creador de belleza
# publica de todo, asi que EL CREADOR NO PUEDE SER EL CRITERIO DE ENTRADA.
#
# Diseno definitivo, con cada pieza en su papel:
#
#   LISTA DE CREADORES = MARCO MUESTRAL. Responde "donde miro", no "que entra".
#       Es la unica forma barata que da la API de ver un video recien nacido:
#       playlistItems cuesta 1 unidad y devuelve todo lo que publico un canal.
#       search.list cuesta 100, tope 50 resultados, y ordena por relevancia, o
#       sea que estructuralmente NO encuentra un video con 2 horas y 30 vistas.
#       Sin marco muestral no hay t0. Por eso la lista se mantiene AMPLIA: solo
#       se sacan los canales que, con evidencia suficiente, nunca producen nada
#       util, y se sacan por ahorro de cuota, no por criterio cientifico.
#
#   MARCA es_belleza EN CADA VIDEO = CRITERIO DE INCLUSION. Es lo que decide
#       que entra al estudio, y se calcula sobre el titulo, la descripcion y las
#       etiquetas DEL VIDEO.
#
#   DATOS DEL CREADOR = ENRIQUECIMIENTO. La mediana de vistas de sus ultimos 20
#       videos es el denominador de la etiqueta; sus suscriptores y su ritmo son
#       variables de contexto. Nada de eso selecciona: describe.
#
# La marca se GUARDA, no se aplica como filtro al recolectar. Es una regla de
# palabras y falla: en la primera version se le escapaban "rizos sin calor",
# "yoga facial" y "aceite de romero", que son belleza pura. Guardar la marca
# permite corregir el vocabulario y volver a evaluar sin recolectar de nuevo,
# que es el mismo principio que rige todo el proyecto: lo crudo se archiva, lo
# derivado se recalcula.

# El vocabulario va por grupos para que la marca sea AUDITABLE: no solo dice si
# un video es de belleza, sino por que grupo entro. Ampliarlo es la principal
# palanca de calidad del dataset.
VOCABULARIO_BELLEZA = {
    "maquillaje": [
        "maquillaje", "makeup", "labial", "lipstick", "lip combo", "gloss",
        "corrector", "rubor", "blush", "sombra de ojo", "delineado", "delineador",
        "rimel", "rímel", "mascara de pesta", "base de maquillaje", "prebase",
        "iluminador", "contorno", "bronceador", "brocha", "beauty blender",
        "swatch", "cut crease", "pestan postiza", "pestañ postiza", "ceja",
    ],
    "cuidado_piel": [
        "skincare", "cuidado de la piel", "cuidado facial", "rutina facial",
        "rutina de skincare", "limpieza facial", "serum", "suero facial",
        "hidratant", "exfoli", "mascarilla", "acne", "acné", "espinilla",
        "punto negro", "poros", "retinol", "niacinamida", "hialuronico",
        "hialurónico", "vitamina c", "protector solar", "bloqueador solar",
        "antiedad", "arruga", "ojera", "papada", "yoga facial", "rejuvenec",
        "firmeza", "colageno", "colágeno", "dermatolog", "piel grasa",
        "piel seca", "piel mixta", "glow", "tratamiento facial",
    ],
    "cabello": [
        "cabello", "pelo", "peinado", "hairstyle", "shampoo", "champu", "champú",
        "acondicionador", "rizos", "rizo", "crespo", "curly", "ondas",
        "sin calor", "heatless", "trenza", "braid", "alisado", "keratina",
        "queratina", "botox capilar", "tinte", "tintura", "mechas", "balayage",
        "decolorac", "capul", "flequillo", "aceite de romero", "rosemary oil",
        "caida del cabello", "caída del cabello", "cuero cabelludo", "extensiones",
    ],
    "unas": [
        "uña", "uñas", "unas decorad", "nail", "manicure", "manicura", "pedicure",
        "esmalte", "semipermanente", "acrilica", "acrílica", "kapping",
    ],
    "cuerpo_estetica": [
        "depilac", "cera depilat", "celulitis", "estria", "estría", "talones",
        "talon agrietado", "bronceado", "autobronceante", "masaje reductor",
        "corporal", "crema corporal", "desodorante", "perfume", "fragancia",
        "spa", "estetica", "estética",
    ],
    "producto_marca": [
        "cosmetic", "belleza", "beauty", "haul", "resena de producto",
        "reseña de producto", "boticario", "esika", "ésika", "yanbal", "natura",
        "avon", "belcorp", "cyzone", "loreal", "l'oreal", "maybelline", "nivea",
        "cerave", "cetaphil", "la roche", "eucerin", "neutrogena", "morphe",
        "belfan", "dermaglos", "lentes de contacto",
    ],
}

# Terminos cortos que ademas exigen que la palabra TERMINE ahi. Sin esto "spa"
# hace match dentro de "eSPAcio", "eSPAna" y "desaparecida", y llego a marcar
# como belleza noticias de secuestros: 87 marcas falsas en el primer dia.
_EXACTOS = {"spa", "pelo", "nail", "hair", "glow", "base", "primer", "ondas",
            "sombra", "contorno", "corporal", "gloss", "blush", "curls"}


FRONTERA = '\\b'


def _regex(termino):
    """Un termino siempre debe EMPEZAR palabra; los cortos ademas terminarla.

    El resto se deja como prefijo a proposito, para que 'hidratant' agarre
    'hidratante' e 'hidratantes', y 'ceja' agarre 'cejas' -- pero no 'conCEJAl',
    porque la frontera del principio lo impide.
    """
    cierre = FRONTERA if termino.lower() in _EXACTOS else ''
    return FRONTERA + re.escape(termino) + cierre


_PAT_GRUPO = {g: re.compile("|".join(_regex(v) for v in vs), re.I)
              for g, vs in VOCABULARIO_BELLEZA.items()}


def tema_de(*textos):
    """Devuelve los grupos de belleza que menciona el texto, separados por '+'.

    Cadena vacia si no menciona ninguno. Guardar el grupo y no solo un si/no
    hace la marca auditable: se puede ver POR QUE se incluyo cada video, y
    revisar un grupo entero cuando se sospeche que esta metiendo ruido.
    """
    junto = " ".join(str(t) for t in textos
                     if t is not None and not (isinstance(t, float) and pd.isna(t)))
    if not junto.strip():
        return ""
    return "+".join(g for g, pat in _PAT_GRUPO.items() if pat.search(junto))


def es_belleza(*textos):
    """True si el texto menciona vocabulario de belleza de cualquier grupo."""
    return tema_de(*textos) != ""


# --- Alcance del marco muestral --------------------------------------------
#
# Estos umbrales NO deciden que entra al estudio: deciden a que canales vale la
# pena mirarles las subidas todos los dias (1 unidad de cuota cada uno). Por eso
# son deliberadamente laxos: dejar de mirar a un canal es perder para siempre
# los videos que publique, mientras que mirarlo de mas solo cuesta 1 unidad.
# Se saca a un canal solo cuando hay evidencia clara y suficiente de que nunca
# produce nada relevante, que es el caso de un noticiero.
UMBRAL_BELLEZA = 10             # % de sus videos que toca al menos un grupo
MIN_VIDEOS_PARA_EVALUAR = 8     # evidencia minima para sacar a alguien

# --- Alcance geografico: solo Colombia (desde el 23 de septiembre) -----------
#
# El 23-sep se midio que la mitad de lo recolectado estaba en ingles: el
# descubrimiento traia creadores de belleza de cualquier pais y la lista de
# seguidos crecia sola. La tesis es sobre Colombia, asi que desde entonces solo
# se siguen creadores colombianos o dudosos.
#
# La API no dice de que pais es un video, y del canal solo da el pais que el
# creador declara (y 4 de cada 10 no declaran). La regla, en orden:
#   1. Lo que Valen marque en revisar_colombia.csv (ES_COLOMBIA = SI / NO). Manda.
#   2. Declara Colombia -> SI.  Declara otro pais -> NO.
#   3. No declara, pero su nombre, descripcion o videos mencionan Colombia
#      (ciudades, "colombiana", +57, .com.co) -> SI.
#   4. No declara, sin pistas, y publica en espanol -> DUDOSO. Se le sigue
#      mirando (puede ser colombiano) mientras Valen decide.
#   5. No declara, sin pistas, y no publica en espanol -> NO.
#
# Nada de esto borra datos: lo ya recolectado de un canal NO se conserva y el
# analisis lo excluye con esta marca.
PISTAS_COLOMBIA = re.compile(
    r"colombi|bogot[aá]|medell[ií]n|\bcali\b|barranquilla|cartagena de indias|"
    r"bucaramanga|pereira|manizales|santa marta|c[uú]cuta|ibagu[eé]|"
    r"villavicencio|monter[ií]a|\bneiva\b|\bpaisa\b|\bparce\b|\+57\b|\.com\.co\b",
    re.IGNORECASE)
MIN_ESPANOL_DUDOSO = 0.5        # fraccion de sus videos en espanol para DUDOSO
REVISION_COLOMBIA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "revisar_colombia.csv")

# --- Descubrimiento (carril B) ---------------------------------------------

# Categorias de YouTube donde vive el contenido de belleza.
#   26 = Howto & Style   (el corazon: tutoriales, rutinas, resenas)
#   22 = People & Blogs  (vlogs donde la belleza aparece mezclada con vida diaria)
CATEGORIAS_TENDENCIA = [("26", "Howto & Style"), ("22", "People & Blogs")]
REGION = "CO"

# Consultas de "mas vistos recientes". Cada una cuesta 100 unidades, asi que no se
# corren todas cada dia: se rota una tajada diaria (ver CONSULTAS_POR_DIA).
#
# Las consultas viven en consultas_busqueda.txt (una por linea) para que Valen
# pueda agregar marcas, tiendas o creadores sin tocar el codigo. Si el archivo no
# existe se usa esta lista.
#
# 23-sep: se reescribieron. Las anteriores eran genericas ("tutorial maquillaje",
# "peinados faciles") y trajeron el 69 % del volumen desde creadores de otros
# paises: pedirle a YouTube regionCode=CO solo significa "que se pueda ver en
# Colombia", y relevanceLanguage=es es una preferencia, no un filtro. Al ordenar
# por mas vistos ganan los exitos mundiales. Las nuevas nombran cosas que solo
# existen aqui: ciudades, marcas y tiendas colombianas. Cuanto rinde cada una se
# mide con rendimiento_busquedas.py.
CONSULTAS_ARCHIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "consultas_busqueda.txt")
CONSULTAS_MAS_VISTOS = [
    "maquillaje colombia",
    "skincare colombia",
    "maquillaje medellin",
    "maquillaje bogota",
    "maquillaje barranquilla",
    "belleza cali",
    "peluqueria bogota",
    "unas medellin",
    "productos de belleza colombianos",
    "skincare economico colombia",
    "vogue cosmeticos",
    "samy cosmeticos",
    "atenea maquillaje",
    "esika maquillaje",
    "yanbal colombia",
    "masglo esmaltes",
    "savital shampoo",
    "konzil cabello",
    "dollarcity maquillaje",
    "d1 skincare",
    "farmatodo skincare",
    "cruz verde skincare",
]
CONSULTAS_POR_DIA = 8
DIAS_VENTANA_BUSQUEDA = 7      # publishedAfter: solo videos recientes


def cargar_consultas():
    """Las consultas del archivo editable; si no hay, las de este script."""
    if os.path.exists(CONSULTAS_ARCHIVO):
        with io.open(CONSULTAS_ARCHIVO, encoding="utf-8-sig") as fh:
            lineas = [x.strip() for x in fh]
        propias = [x for x in lineas if x and not x.startswith("#")]
        if propias:
            return propias
    return CONSULTAS_MAS_VISTOS

# --- Linea base de cada canal ----------------------------------------------
#
# Para decir que a un video le fue bien hay que compararlo con lo que ESE canal
# logra normalmente: 100.000 vistas es una explosion en un canal de 20.000 subs y
# un martes cualquiera en uno de un millon. Esa referencia es el denominador de
# la etiqueta y no se estaba guardando.
#
# No corre prisa (los videos viejos ya casi no se mueven, su conteo se puede leer
# cuando sea), asi que va una vez por semana. Se aprovechan los IDs que el carril
# A ya trajo de la lista de subidas, de modo que solo cuesta el videos.list:
# ~1 unidad por cada 50 videos leidos.
#
# Se guardan las VISTAS DE CADA VIDEO, no la mediana ya calculada: la mediana es
# un derivado y los derivados se recalculan, no se archivan.
DIAS_ENTRE_LINEAS_BASE = 7
VIDEOS_LINEA_BASE = 20

# --- Comentarios -----------------------------------------------------------

# Topes de videos a los que se les leen comentarios por corrida. El tope real lo
# pone la cuota que quede libre despues de lo irremplazable (ver reparto en main):
# estos numeros son solo el techo.
MAX_VIDEOS_COMENTARIOS = 2500          # corrida completa
MAX_VIDEOS_COMENTARIOS_RAPIDO = 400    # pasada rapida
PAGINAS_COMENTARIOS = 3        # normal: hasta 300 comentarios nuevos por video
PAGINAS_COMENTARIOS_PROFUNDO = 20

# Cuanto cuesta en promedio leerle los comentarios a un video, medido el 7 de
# septiembre: 771 llamadas para 490 videos. Sirve para repartir la cuota sobrante.
COSTO_MEDIO_COMENTARIOS = 1.6

# --- Cuota -----------------------------------------------------------------

PRESUPUESTO_DIARIO = 9000      # de 10.000; el margen es para corridas manuales

COSTOS = {
    "search.list": 100,
    "videos.list": 1,
    "channels.list": 1,
    "playlistItems.list": 1,
    "commentThreads.list": 1,
}

# --- Archivos --------------------------------------------------------------

REG_VIDEOS = os.path.join(DATOS, "registro_videos.csv")
REG_CANALES = os.path.join(DATOS, "registro_canales.csv")
EST_COMENTARIOS = os.path.join(DATOS, "estado_comentarios.csv")
OBS_VIDEOS = os.path.join(DATOS, "obs_videos.csv")
OBS_CANALES = os.path.join(DATOS, "obs_canales.csv")
COMENTARIOS = os.path.join(DATOS, "comentarios.csv")
OBS_COMENTARIOS = os.path.join(DATOS, "obs_comentarios.csv")
CAMBIOS_META = os.path.join(DATOS, "cambios_metadatos.csv")
BASE_CANALES = os.path.join(DATOS, "base_videos_canal.csv")
BITACORA = os.path.join(DATOS, "bitacora_cuota.csv")
# Que devolvio cada busqueda (desde el 23-sep). Sin esto no hay forma de saber que
# consulta trae creadores colombianos y cual solo gasta cuota.
BITACORA_BUSQUEDAS = os.path.join(DATOS, "bitacora_busquedas.csv")
COLS_BUSQUEDA = ["momento_utc", "consulta", "posicion", "video_id"]
CANDADO = os.path.join(DATOS, "candado.txt")
LOG = os.path.join(DATOS, "log_recolector.txt")

SEMILLA = os.path.join(PROY, "candidatos_lista_semilla.csv")

# Si un candado lleva mas de esto sin soltarse, se asume que la corrida que lo
# puso murio (se apago el equipo, se cerro la ventana) y se puede seguir.
HORAS_CANDADO_VENCIDO = 3


# ===========================================================================
# UTILIDADES
# ===========================================================================

def ahora():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.isoformat(timespec="seconds")


def leer_utc(valor):
    if valor is None:
        return None
    if isinstance(valor, float) and pd.isna(valor):
        return None
    txt = str(valor).strip()
    if not txt or txt.lower() in ("nan", "nat", "none", "<na>"):
        return None
    try:
        return datetime.fromisoformat(txt.replace("Z", "+00:00"))
    except ValueError:
        return None


def texto(valor):
    """Convierte a cadena limpia tolerando NaN, pd.NA y None.

    Hace falta porque los registros maestros vuelven de un CSV: una celda vacia
    llega como NaN o pd.NA, y `pd.NA or ""` lanza excepcion en vez de dar "".
    """
    if valor is None or valor is pd.NA:
        return ""
    try:
        if pd.isna(valor):
            return ""
    except (TypeError, ValueError):
        pass
    t = str(valor).strip()
    return "" if t.lower() in ("nan", "none", "<na>") else t


def anexar(filas, archivo, columnas):
    """Agrega filas a una bitacora append-only cuidando que las columnas cuadren.

    Si el script gana una columna nueva, un append a secas la escribiria SIN
    encabezado y el CSV quedaria ilegible. Aqui el historico se migra primero
    (columna nueva vacia en las filas viejas) y solo despues se anexa.
    """
    if not filas:
        return
    df = pd.DataFrame(filas, columns=columnas)
    if not os.path.exists(archivo):
        df.to_csv(archivo, index=False, encoding="utf-8-sig")
        return

    with io.open(archivo, encoding="utf-8-sig", newline="") as fh:
        viejas = next(csv.reader(fh))
    if viejas != columnas:
        if columnas[:len(viejas)] != viejas:
            sys.exit("Las columnas de " + os.path.basename(archivo) + " cambiaron "
                     "de una forma que no es solo agregar al final. No se escribe "
                     "nada para no perder historico.")
        _migrar(archivo, columnas)
        print("   (historico migrado:", ", ".join(columnas[len(viejas):]) + ")")
    df.to_csv(archivo, mode="a", header=False, index=False, encoding="utf-8-sig")


def _migrar(archivo, cabecera):
    tmp = archivo + ".tmp"
    ent = io.open(archivo, encoding="utf-8-sig", newline="")
    sal = io.open(tmp, "w", encoding="utf-8-sig", newline="")
    try:
        lector = csv.reader(ent)
        escritor = csv.writer(sal, lineterminator="\r\n")
        next(lector)
        escritor.writerow(cabecera)
        for fila in lector:
            escritor.writerow(fila + [""] * (len(cabecera) - len(fila)))
    finally:
        ent.close()
        sal.close()
    os.replace(tmp, archivo)


def guardar_maestro(df, archivo):
    """Reescribe un registro maestro de forma atomica (tmp + replace)."""
    tmp = archivo + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, archivo)


def hash_meta(titulo, descripcion, tags):
    crudo = "|".join([str(titulo or ""), str(descripcion or ""), str(tags or "")])
    return hashlib.sha1(crudo.encode("utf-8", "replace")).hexdigest()[:16]


_DUR = re.compile(r"^P(?:(\d+)D)?T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


def a_segundos(txt):
    m = _DUR.match(txt or "")
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


def tomar_candado():
    """Impide que dos corridas se pisen.

    Los registros maestros se reescriben enteros en cada corrida. Si la tarea
    programada arranca justo cuando alguien le dio doble clic al .bat, la
    segunda en terminar pisa a la primera y se pierden las altas de video de
    esa corrida. Este candado hace que la segunda simplemente no arranque.
    """
    try:
        fd = os.open(CANDADO, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            edad = (time.time() - os.path.getmtime(CANDADO)) / 3600.0
            with io.open(CANDADO, encoding="utf-8") as fh:
                quien = fh.read().strip()
        except Exception:
            edad, quien = 0, "?"
        if edad < HORAS_CANDADO_VENCIDO:
            print("Ya hay otra corrida en marcha (%s, hace %.1f h). No se hace nada."
                  % (quien, edad))
            print("Si estas seguro de que no hay ninguna, borra", CANDADO)
            return False
        print("(habia un candado vencido de hace %.1f h; se ignora)" % edad)
        os.remove(CANDADO)
        fd = os.open(CANDADO, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        fh.write("pid %d, arranco %s" % (os.getpid(), iso(ahora())))
    return True


def soltar_candado():
    try:
        os.remove(CANDADO)
    except OSError:
        pass


def paso_de_redondeo(subs):
    """Cada cuantos suscriptores se mueve el numero que reporta YouTube.

    YouTube publica el conteo con 3 cifras significativas a partir de los miles:
    un canal de 811.000 se mueve de mil en mil. Sin esta columna, un delta de
    +10.000 en un canal de un millon parece crecimiento fuerte cuando puede ser
    un solo escalon de redondeo.
    """
    if subs is None or pd.isna(subs) or subs < 1000:
        return 1
    return int(10 ** max(0, int(math.floor(math.log10(abs(subs)))) - 2))


# ===========================================================================
# CUOTA
# ===========================================================================

class Cuota(object):
    """Contabilidad de cuota con corte de dia y freno automatico.

    La cuota de YouTube se reinicia a medianoche del Pacifico. Aqui el corte se
    toma a las 08:00 UTC (medianoche PST). En horario de verano el reinicio real
    es una hora antes, asi que este corte es conservador: en el peor caso el
    script cree tener menos cuota de la que tiene, nunca al reves.
    """

    def __init__(self, presupuesto, modo):
        self.presupuesto = presupuesto
        self.modo = modo
        self.dia = self._dia(ahora())
        self.gastado_antes = self._gastado_hoy()
        self.gastado = 0
        self.pendientes = []
        self.agotada = False
        # Cuota apartada para lo irremplazable. Ver reservar().
        self.reserva = 0

    @staticmethod
    def _dia(dt):
        return (dt - timedelta(hours=8)).strftime("%Y-%m-%d")

    def _gastado_hoy(self):
        if not os.path.exists(BITACORA):
            return 0
        try:
            d = pd.read_csv(BITACORA)
        except Exception:
            return 0
        if d.empty or "dia_cuota" not in d.columns:
            return 0
        return int(d.loc[d["dia_cuota"] == self.dia, "costo"].sum())

    @property
    def total(self):
        return self.gastado_antes + self.gastado

    @property
    def libre(self):
        return self.presupuesto - self.total - self.reserva

    def reservar(self, unidades, motivo=""):
        """Aparta cuota para una etapa posterior que no se puede sacrificar.

        Sin esto el gasto es por orden de llegada, y el descubrimiento (600
        unidades en busquedas) corre ANTES de la observacion. La observacion es
        lo unico irremplazable del dia: si un dia falta cuota, lo que debe
        cortarse son las busquedas, no la medicion.
        """
        self.reserva += max(0, int(unidades))
        if motivo:
            print("   (se apartan %d unidades para %s)" % (self.reserva, motivo))

    def liberar(self):
        self.reserva = 0

    def alcanza(self, metodo, veces=1):
        return self.libre >= COSTOS[metodo] * veces

    def cobrar(self, metodo, detalle=""):
        costo = COSTOS[metodo]
        # Chocar contra la RESERVA no es quedarse sin cuota: es que esta etapa ya
        # gasto lo suyo. Marcar 'agotada' aqui haria que se saltara la observacion
        # que la reserva justamente estaba protegiendo.
        if self.presupuesto - self.total < costo:
            self.agotada = True
            return False
        if self.libre < costo:
            return False
        self.gastado += costo
        self.pendientes.append({
            "momento_utc": iso(ahora()),
            "dia_cuota": self.dia,
            "modo": self.modo,
            "metodo": metodo,
            "detalle": str(detalle)[:120],
            "costo": costo,
        })
        return True

    def volcar(self):
        anexar(self.pendientes, BITACORA,
               ["momento_utc", "dia_cuota", "modo", "metodo", "detalle", "costo"])
        self.pendientes = []


def cliente():
    load_dotenv(os.path.join(PROY, ".env"))
    key = os.environ.get("YT_API_KEY")
    if not key:
        sys.exit("ERROR: falta YT_API_KEY en el archivo .env (ver README.md)")
    return build("youtube", "v3", developerKey=key, cache_discovery=False)


def ejecutar(peticion, cuota, metodo, detalle="", reintentos=2):
    """Llama a la API cobrando la cuota antes y tolerando fallos transitorios.

    La cuota se cobra aunque la llamada falle: Google la descuenta igual.
    """
    for intento in range(reintentos + 1):
        if not cuota.cobrar(metodo, detalle):
            return None
        try:
            return peticion.execute()
        except HttpError as e:
            razon = str(getattr(e, "reason", "")) or str(e)
            if "quota" in razon.lower():
                cuota.agotada = True
                print("   ! cuota de la API agotada:", razon[:80])
                return None
            estado = getattr(getattr(e, "resp", None), "status", None)
            if estado in (403, 404):
                return None
            if intento < reintentos:
                time.sleep(2 * (intento + 1))
                continue
            return None
        except Exception:
            if intento < reintentos:
                time.sleep(2 * (intento + 1))
                continue
            return None
    return None


# ===========================================================================
# REGISTROS MAESTROS
# ===========================================================================

COLS_REG_VIDEO = [
    "video_id", "canal_id", "canal", "handle",
    "publicado_utc", "duracion_seg", "es_short", "categoria_id",
    "idioma_default", "idioma_audio", "titulo", "descripcion", "tags",
    "temas", "licencia", "hecho_para_ninos", "hash_meta",
    # EL CRITERIO DE INCLUSION, calculado sobre el texto de ESTE video.
    # Se guarda, no se aplica como filtro: el vocabulario se puede corregir
    # despues y volver a evaluar sin recolectar de nuevo.
    "es_belleza", "tema",
    "primera_obs_utc", "edad_primera_obs_h", "vistas_primera_obs",
    "censurado_izquierda", "en_cohorte", "origen",
    "estado", "motivo_cierre", "ultima_obs_utc", "n_obs",
    "vistas_ultima", "pico_delta_vph", "obs_apagado",
    "comentarios_capturados", "ultimo_comentario_utc",
]

COLS_REG_CANAL = [
    "canal_id", "canal", "handle", "pais_declarado", "uploads",
    "descripcion", "creado", "origen", "primera_aparicion_utc",
    "en_cohorte", "suscriptores_ultimo", "videos_ultimo",
    # Evidencia de tema. 'pct_belleza' es la mezcla de las dos estimaciones y es
    # la que decide; 'en_cohorte_manual' es la decision humana y SIEMPRE manda.
    "pct_curaduria", "pct_propio", "n_videos_evaluados", "pct_belleza",
    "senal_colombia", "en_cohorte_manual",
    # Alcance geografico (desde el 23-sep). 'colombia' = SI / DUDOSO / NO, lo
    # calcula colombia_de(); 'colombia_manual' sale de revisar_colombia.csv y
    # SIEMPRE manda. 'senal_colombia' queda solo como historico: para los canales
    # descubiertos se llenaba con un criterio que no media pais.
    "colombia", "colombia_manual",
]

# Cuantos videos miro preparar_curaduria.py para estimar pct_curaduria. Es el
# peso que se le da a esa estimacion al mezclarla con la propia.
N_VIDEOS_CURADURIA = 20


def cargar_maestro(archivo, columnas, indice):
    if not os.path.exists(archivo):
        return {}
    d = pd.read_csv(archivo, dtype={indice: str})
    for c in columnas:
        if c not in d.columns:
            d[c] = pd.NA
    d = d[columnas]
    return {str(r[indice]): dict(r) for _, r in d.iterrows()}


def _evidencia_de_curaduria():
    """Lee revision_semilla.csv, que ya trae el tema de cada canal calculado.

    preparar_curaduria.py mide, con los ultimos 20 videos de cada canal, que
    porcentaje es de belleza, y busca pistas textuales de que el canal es
    colombiano. Esa evidencia ya existia y la primera version del recolector la
    ignoraba, que fue justamente el error. Devuelve {canal_id: (pct, senal_co)}.
    """
    ruta = os.path.join(PROY, "revision_semilla.csv")
    if not os.path.exists(ruta):
        return {}
    try:
        d = pd.read_csv(ruta)
    except Exception:
        return {}
    if "pct_videos_de_belleza" not in d.columns:
        return {}
    ev = {}
    for _, r in d.iterrows():
        pais = str(r.get("pais", ""))
        pistas = r.get("pistas_de_colombia")
        senal = ("CO" in pais.upper() or "COLOMBIA" in pais.upper()
                 or (pd.notna(pistas) and str(pistas).strip() != ""))
        ev[str(r["canal_id"])] = (r.get("pct_videos_de_belleza"), "SI" if senal else "NO")
    return ev


def sembrar_canales(canales):
    """Incorpora la lista de candidatos, filtrando POR TEMA y no por pais.

    No toca candidatos_lista_semilla.csv ni revision_semilla.csv: son de
    descubrir_canales.py y de la curaduria manual de Valen. Aqui solo se LEEN,
    en cada corrida, para recoger las decisiones nuevas.

    Reglas, en orden de prioridad:
      1. Si Valen lo marco incluir_en_semilla = SI o NO, eso manda. Siempre.
      2. Si no, entra si publica belleza (>= UMBRAL_BELLEZA) Y hay senal de que
         es colombiano (pais declarado o pistas en el texto).
    """
    if not os.path.exists(SEMILLA):
        return 0, 0

    d = pd.read_csv(SEMILLA)
    marca = (d.get("incluir_en_semilla", pd.Series(dtype=object))
              .astype(str).str.upper().str.strip())
    evidencia = _evidencia_de_curaduria()

    if not evidencia:
        print("   ! no se encontro revision_semilla.csv con la columna de tema.")
        print("     Correr revisar_semilla.bat para generarla; mientras tanto el")
        print("     filtro de belleza se apoyara solo en los titulos ya recolectados.")

    nuevos = actualizados = admitidos = 0
    momento = iso(ahora())

    for i, r in d.iterrows():
        cid = str(r["canal_id"])
        if str(r.get("handle", "")) in EXCLUIR_HANDLES:
            continue

        decision_manual = marca.iloc[i] if marca.iloc[i] in ("SI", "NO") else ""
        pct, senal = evidencia.get(cid, (pd.NA, ""))

        # ¿Se sigue este canal? La curaduria manda; si no hay, decide el tema.
        if decision_manual:
            entra = decision_manual == "SI"
        elif pd.notna(pct):
            entra = (float(pct) >= UMBRAL_BELLEZA) and senal == "SI"
        else:
            entra = False       # sin evidencia de tema no se sigue a nadie

        if not entra and cid not in canales:
            continue
        if entra:
            admitidos += 1

        if cid in canales:
            c = canales[cid]
            c["pct_curaduria"] = pct
            c["senal_colombia"] = senal
            if decision_manual:
                c["en_cohorte_manual"] = decision_manual
            actualizados += 1
            continue

        canales[cid] = {
            "canal_id": cid, "canal": r.get("canal"), "handle": r.get("handle"),
            "pais_declarado": r.get("pais_declarado"), "uploads": r.get("uploads"),
            "descripcion": r.get("descripcion"), "creado": r.get("creado"),
            "origen": "semilla", "primera_aparicion_utc": momento,
            "en_cohorte": "SI", "suscriptores_ultimo": r.get("suscriptores"),
            "videos_ultimo": r.get("videos"),
            "pct_curaduria": pct, "pct_propio": pd.NA, "n_videos_evaluados": pd.NA,
            "pct_belleza": pct, "senal_colombia": senal,
            "en_cohorte_manual": decision_manual,
        }
        nuevos += 1

    fuente = ("curaduria manual" if (marca.isin(["SI", "NO"])).any()
              else "filtro automatico: belleza >= %d%% y senal de Colombia" % UMBRAL_BELLEZA)
    print("   criterio: %s" % fuente)
    print("   candidatos que pasan el filtro: %d de %d" % (admitidos, len(d)))
    return nuevos, actualizados


def completar_marcas(videos):
    """Calcula es_belleza/tema en los videos registrados antes de que existieran.

    Tambien recalcula los que ya la tienen cuando cambia el vocabulario: la
    marca es un derivado del texto guardado, y los derivados se rehacen. Por eso
    ampliar la lista de palabras mejora TODO el historico, no solo lo nuevo.
    """
    cambiados = 0
    for v in videos.values():
        nuevo = tema_de(v.get("titulo"), str(v.get("descripcion") or "")[:400],
                        v.get("tags"))
        if texto(v.get("tema")) != nuevo or texto(v.get("es_belleza")) not in ("SI", "NO"):
            v["tema"] = nuevo
            v["es_belleza"] = "SI" if nuevo else "NO"
            cambiados += 1
    return cambiados


def _colombia_manual():
    """Lee las decisiones de Valen en revisar_colombia.csv: {canal_id: SI/NO}."""
    if not os.path.exists(REVISION_COLOMBIA):
        return {}
    try:
        d = pd.read_csv(REVISION_COLOMBIA, dtype=str, encoding="utf-8-sig")
    except Exception:
        return {}
    if "ES_COLOMBIA" not in d.columns:
        return {}
    marca = d.ES_COLOMBIA.fillna("").str.upper().str.strip().str.replace("Í", "I")
    return {cid: m for cid, m in zip(d.canal_id.astype(str), marca) if m in ("SI", "NO")}


def colombia_de(c, textos=(), n_espanol=0, n_con_idioma=0):
    """SI / DUDOSO / NO para un canal. Ver PISTAS_COLOMBIA para la regla."""
    manual = texto(c.get("colombia_manual")).upper()
    if manual in ("SI", "NO"):
        return manual
    pais = texto(c.get("pais_declarado")).upper()
    if pais == "CO":
        return "SI"
    if pais:
        return "NO"
    propio = " ".join([texto(c.get("canal")), texto(c.get("handle")),
                       texto(c.get("descripcion"))])
    if PISTAS_COLOMBIA.search(propio) or any(PISTAS_COLOMBIA.search(t) for t in textos):
        return "SI"
    if n_con_idioma == 0 or n_espanol / n_con_idioma >= MIN_ESPANOL_DUDOSO:
        return "DUDOSO"         # sin evidencia de idioma todavia, o en espanol
    return "NO"


def recalcular_pais(videos, canales):
    """Recalcula la marca 'colombia' de todos los canales con lo ya recolectado."""
    manual = _colombia_manual()
    textos = collections.defaultdict(list)
    idioma = collections.defaultdict(lambda: [0, 0])      # [en espanol, con idioma]
    for v in videos.values():
        cid = str(v.get("canal_id") or "")
        if not cid:
            continue
        textos[cid].append(texto(v.get("titulo")) + " " + texto(v.get("descripcion"))[:1500])
        lang = (texto(v.get("idioma_default")) or texto(v.get("idioma_audio"))).lower()
        if lang:
            idioma[cid][1] += 1
            idioma[cid][0] += lang.startswith("es")
    cuenta = collections.Counter()
    for cid, c in canales.items():
        c["colombia_manual"] = manual.get(cid, "")
        c["colombia"] = colombia_de(c, textos.get(cid, ()), *idioma[cid])
        cuenta[c["colombia"]] += 1
    return cuenta


def recalcular_cohorte(videos, canales):
    """Decide que canales se siguen, a partir de la evidencia acumulada.

    El porcentaje de belleza se recalcula con TODOS los titulos que ya tenemos de
    cada canal: los de sus videos registrados mas los de la linea base semanal.
    Cuantos mas videos, mejor la estimacion.

    La decision manual (en_cohorte_manual) siempre gana sobre el calculo: si
    Valen marca NO a un canal, no vuelve a entrar por mucho que hable de labiales.

    Desde el 23-sep un canal que no es de Colombia (colombia = NO) queda fuera
    sin importar su tema. Los DUDOSOS se siguen mientras Valen decide.
    """
    recalcular_pais(videos, canales)

    # Evidencia: la marca que ya lleva cada video registrado de ese canal.
    marcas = collections.defaultdict(list)
    for v in videos.values():
        if v.get("canal_id"):
            marcas[str(v["canal_id"])].append(texto(v.get("es_belleza")) == "SI")

    # Mas la linea base semanal, que trae los ultimos 20 videos de cada canal.
    if os.path.exists(BASE_CANALES):
        try:
            b = pd.read_csv(BASE_CANALES, usecols=["canal_id", "titulo"])
            for cid, t in zip(b.canal_id.astype(str), b.titulo):
                marcas[cid].append(es_belleza(t))
        except (ValueError, KeyError):
            pass   # la linea base todavia no guarda titulos

    dentro = fuera = sin_evidencia = 0
    for cid, c in canales.items():
        # --- Estimacion propia, con los titulos que ya tenemos de este canal ---
        muestras = marcas.get(cid, [])
        n_propio = len(muestras)
        if n_propio:
            c["pct_propio"] = round(100.0 * sum(muestras) / n_propio, 1)
            c["n_videos_evaluados"] = n_propio

        # --- Mezcla de las dos estimaciones, ponderada por cuantos videos vio
        # cada una. Sin esto, un canal del que solo hemos visto UN video (que
        # resulto no ser de belleza) tumbaba una estimacion de 20 videos hecha
        # por la curaduria. Paso de verdad: se cayeron Holy Cosmetics y
        # Farmacia Pasteur, que si son de belleza.
        partes = []
        pct_cur = pd.to_numeric(pd.Series([c.get("pct_curaduria")]),
                                errors="coerce").iloc[0]
        if pd.notna(pct_cur):
            partes.append((float(pct_cur), N_VIDEOS_CURADURIA))
        if n_propio:
            partes.append((float(c["pct_propio"]), n_propio))

        if partes:
            peso = sum(w for _, w in partes)
            pct = round(sum(p * w for p, w in partes) / peso, 1)
            c["pct_belleza"] = pct
        else:
            peso, pct = 0, None

        # --- Decision ---
        manual = texto(c.get("en_cohorte_manual")).upper()
        if manual in ("SI", "NO"):
            c["en_cohorte"] = manual
        elif c.get("colombia") == "NO":
            c["en_cohorte"] = "NO"
        elif pct is not None and peso >= MIN_VIDEOS_PARA_EVALUAR:
            c["en_cohorte"] = "SI" if pct >= UMBRAL_BELLEZA else "NO"
        else:
            # Poca evidencia: se mira si AL MENOS UNO de sus videos conocidos es
            # de belleza. Es la regla proporcional a lo que sabemos.
            #
            # El beneficio de la duda a secas no servia: como el descubrimiento
            # registra todo lo que sale en tendencias sin filtrar, cada canal de
            # bromas entraba al marco y se le miraban las subidas 8 dias antes de
            # poder sacarlo. Se midieron 45 canales asi en el primer dia.
            #
            # Ojo: esto NO descarta ningun video. El video que trajo al canal
            # sigue registrado y se sigue observando. Lo unico que se decide aqui
            # es si vale la pena gastar 1 unidad diaria mirando ese canal.
            c["en_cohorte"] = "SI" if any(muestras) else "NO"
            sin_evidencia += 1

        if str(c["en_cohorte"]) == "SI":
            dentro += 1
        else:
            fuera += 1
    return dentro, fuera, sin_evidencia


# ===========================================================================
# LECTURA DE VIDEOS
# ===========================================================================

PARTES_VIDEO = "snippet,statistics,contentDetails,topicDetails,status"


def leer_videos(yt, ids, cuota, detalle=""):
    """videos.list sobre una lista de IDs. 1 unidad por lote de 50, sin importar
    cuantas 'parts' se pidan: por eso se piden todas las utiles."""
    items = []
    ids = [i for i in dict.fromkeys(ids) if i]
    for i in range(0, len(ids), 50):
        if cuota.agotada or not cuota.alcanza("videos.list"):
            break
        lote = ids[i:i + 50]
        r = ejecutar(yt.videos().list(part=PARTES_VIDEO, id=",".join(lote)),
                     cuota, "videos.list", detalle or ("lote de %d" % len(lote)))
        if r is None:
            continue
        items.extend(r.get("items", []))
    return items


def fila_registro(item, momento, origen):
    sn = item["snippet"]
    cd = item.get("contentDetails", {})
    st = item.get("statistics", {})
    pub = leer_utc(sn["publishedAt"])
    dur = a_segundos(cd.get("duration"))
    edad = (momento - pub).total_seconds() / 3600.0
    tags = json.dumps(sn.get("tags", []), ensure_ascii=False)
    temas = json.dumps(item.get("topicDetails", {}).get("topicCategories", []),
                       ensure_ascii=False)
    tema = tema_de(sn.get("title"), (sn.get("description") or "")[:400], tags)
    return {
        "video_id": item["id"],
        "canal_id": sn.get("channelId"),
        "canal": sn.get("channelTitle"),
        "handle": "",
        "publicado_utc": iso(pub),
        "duracion_seg": dur,
        "es_short": "SI" if (dur is not None and dur <= 180) else "NO",
        "categoria_id": sn.get("categoryId"),
        "idioma_default": sn.get("defaultLanguage", ""),
        "idioma_audio": sn.get("defaultAudioLanguage", ""),
        "titulo": sn.get("title"),
        "descripcion": sn.get("description"),
        "tags": tags,
        "temas": temas,
        "licencia": item.get("status", {}).get("license", ""),
        "hecho_para_ninos": item.get("status", {}).get("madeForKids", ""),
        "hash_meta": hash_meta(sn.get("title"), sn.get("description"), tags),
        "es_belleza": "SI" if tema else "NO",
        "tema": tema,
        "primera_obs_utc": iso(momento),
        "edad_primera_obs_h": round(edad, 2),
        "vistas_primera_obs": int(st["viewCount"]) if "viewCount" in st else None,
        # La regla que define el dataset: t0 conocido o no.
        "censurado_izquierda": "NO" if edad <= EDAD_MAX_INGRESO_H else "SI",
        "en_cohorte": "SI" if edad <= EDAD_MAX_INGRESO_H else "NO",
        "origen": origen,
        "estado": "activo",
        "motivo_cierre": "",
        "ultima_obs_utc": iso(momento),
        "n_obs": 0,
        "vistas_ultima": pd.NA,
        "pico_delta_vph": 0.0,
        "obs_apagado": 0,
        "comentarios_capturados": 0,
        "ultimo_comentario_utc": "",
    }


def registrar(items, videos, canales, momento, origen):
    """Da de alta videos nuevos.

    Devuelve (registrados, con t0 limpio, de esos marcados como belleza).

    NO se descarta nada por tema. Cada video queda con su marca es_belleza y la
    decision de que entra al analisis se toma despues, sobre datos guardados.
    Observar un video cuesta 1/50 de unidad al dia: es mas barato guardarlo y
    marcarlo que arriesgarse a botar un tutorial titulado solo con emojis.
    """
    nuevos = cohorte = belleza = 0
    for it in items:
        vid = it["id"]
        if vid in videos:
            continue
        pub = leer_utc(it["snippet"]["publishedAt"])
        if pub is None:
            continue
        if (momento - pub).total_seconds() / 3600.0 > EDAD_MAX_REGISTRO_H:
            continue

        fila = fila_registro(it, momento, origen)
        cid = fila["canal_id"]
        if cid in canales:
            fila["handle"] = canales[cid].get("handle") or ""
        videos[vid] = fila
        nuevos += 1
        if fila["en_cohorte"] == "SI":
            cohorte += 1
        if fila["es_belleza"] == "SI":
            belleza += 1
    return nuevos, cohorte, belleza


# ===========================================================================
# CARRIL A - COHORTE
# ===========================================================================

def es_caliente(v, momento):
    """Video activo dentro de la ventana de alta frecuencia."""
    if v["estado"] != "activo":
        return False
    pub = leer_utc(v["publicado_utc"])
    if pub is None:
        return False
    return (momento - pub).total_seconds() / 3600.0 <= EDAD_CALIENTE_H


def carril_a(yt, videos, canales, cuota, momento):
    """Revisa las subidas recientes de los canales en cohorte.

    Se piden los contentDetails de la lista de subidas (1 unidad por canal), que
    ya traen videoPublishedAt. Con eso se filtra por edad ANTES de gastar
    videos.list: solo los frescos se leen completos.
    """
    en_cohorte = [c for c in canales.values()
                  if str(c.get("en_cohorte")) == "SI"
                  and c.get("uploads") and str(c.get("uploads")) not in ("nan", "")]
    en_cohorte = en_cohorte[:MAX_CANALES_COHORTE]
    print("   canales a revisar:", len(en_cohorte))

    corte = momento - timedelta(hours=EDAD_MAX_INGRESO_H)
    frescos, revisados = [], 0
    # Ademas de los frescos se guardan TODOS los IDs recientes de cada canal, en
    # orden de subida. No cuestan nada extra (ya vinieron en esta respuesta) y
    # son la materia prima de la linea base semanal.
    ids_por_canal = {}

    for c in en_cohorte:
        if cuota.agotada or not cuota.alcanza("playlistItems.list"):
            print("   ! sin cuota, se cortan las revisiones de canal")
            break
        r = ejecutar(yt.playlistItems().list(
            part="contentDetails", playlistId=c["uploads"], maxResults=50),
            cuota, "playlistItems.list", c.get("canal", ""))
        revisados += 1
        if not r:
            continue
        recientes = []
        for it in r.get("items", []):
            cd = it["contentDetails"]
            pub = leer_utc(cd.get("videoPublishedAt"))
            vid = cd.get("videoId")
            if not vid:
                continue
            recientes.append((pub, vid))
            if pub is not None and pub >= corte and vid not in videos:
                frescos.append(vid)
        recientes.sort(key=lambda x: (x[0] is None, x[0]), reverse=True)
        ids_por_canal[c["canal_id"]] = [v for _, v in recientes[:VIDEOS_LINEA_BASE]]

    print("   canales revisados:", revisados,
          "| videos frescos sin registrar:", len(frescos))
    if not frescos:
        return 0, 0, ids_por_canal
    items = leer_videos(yt, frescos, cuota, "carril A")
    n, c, b = registrar(items, videos, canales, momento, "cohorte")
    if n:
        print("   de ellos marcados como belleza: %d de %d (%.0f%%)"
              % (b, n, 100.0 * b / n))
    return n, c, ids_por_canal


# ===========================================================================
# LINEA BASE DE CADA CANAL
# ===========================================================================

COLS_BASE = ["canal_id", "video_id", "momento_utc", "publicado_utc",
             "edad_dias", "duracion_seg", "es_short", "vistas", "likes",
             "comentarios", "titulo"]


def toca_linea_base(momento):
    """True si ya paso una semana desde la ultima toma de linea base."""
    if not os.path.exists(BASE_CANALES):
        return True
    try:
        d = pd.read_csv(BASE_CANALES, usecols=["momento_utc"])
    except Exception:
        return True
    if d.empty:
        return True
    ult = leer_utc(d["momento_utc"].max())
    if ult is None:
        return True
    return (momento - ult).days >= DIAS_ENTRE_LINEAS_BASE


def linea_base(yt, ids_por_canal, cuota, momento):
    """Lee las vistas de los ultimos videos de cada canal.

    Es el denominador de la etiqueta: cuanto rinde normalmente ESE canal. Se
    guardan las vistas de cada video, NO la mediana: la mediana es un derivado y
    los derivados se recalculan a partir de lo crudo, no se archivan.

    Los IDs vienen del carril A, que ya los trajo, asi que esto solo cuesta el
    videos.list: 1 unidad por cada 50 videos.
    """
    ids, dueno = [], {}
    for cid, lista in ids_por_canal.items():
        for vid in lista:
            if vid not in dueno:
                dueno[vid] = cid
                ids.append(vid)
    if not ids:
        return 0, 0

    items = leer_videos(yt, ids, cuota, "linea base")
    filas = []
    for it in items:
        sn, st = it["snippet"], it.get("statistics", {})
        pub = leer_utc(sn["publishedAt"])
        dur = a_segundos(it.get("contentDetails", {}).get("duration"))
        filas.append({
            "canal_id": dueno.get(it["id"], sn.get("channelId")),
            "video_id": it["id"],
            "momento_utc": iso(momento),
            "publicado_utc": iso(pub) if pub else "",
            "edad_dias": round((momento - pub).total_seconds() / 86400.0, 2) if pub else None,
            "duracion_seg": dur,
            "es_short": "SI" if (dur is not None and dur <= 180) else "NO",
            "vistas": int(st["viewCount"]) if "viewCount" in st else None,
            "likes": int(st["likeCount"]) if "likeCount" in st else None,
            "comentarios": int(st["commentCount"]) if "commentCount" in st else None,
            # El titulo va aqui porque estos 20 videos son la mejor muestra de
            # DE QUE HABLA cada canal. Con el, el filtro de belleza se refresca
            # solo cada semana y no depende de revision_semilla.csv.
            "titulo": sn.get("title"),
        })
    anexar(filas, BASE_CANALES, COLS_BASE)
    return len(filas), len({f["canal_id"] for f in filas})


# ===========================================================================
# CARRIL B - DESCUBRIMIENTO
# ===========================================================================

def carril_b(yt, videos, canales, cuota, momento):
    """Los mas vistos del dia: tendencias de YouTube CO + busquedas recientes."""
    nuevos = cohorte = belleza = 0

    # --- Tendencias reales de YouTube. 1 unidad cada una. ---
    #
    # 'mostPopular' de la categoria 22 es lo que mas ve Colombia en general, no
    # lo que mas ve de belleza, asi que trae mucho ruido. No se descarta: se
    # registra marcado. Lo que no es de belleza sirve ademas como grupo de
    # control de como se ve un viral cualquiera.
    for cat, nombre in CATEGORIAS_TENDENCIA:
        r = ejecutar(yt.videos().list(
            part=PARTES_VIDEO, chart="mostPopular", regionCode=REGION,
            videoCategoryId=cat, maxResults=50),
            cuota, "videos.list", "tendencias " + nombre)
        if not r:
            continue
        items = r.get("items", [])
        n, c, b = registrar(items, videos, canales, momento, "tendencia:" + cat)
        print("   tendencias CO / %-14s: %3d videos -> %2d nuevos, %2d de belleza"
              % (nombre, len(items), n, b))
        nuevos += n
        cohorte += c
        belleza += b

    # --- Busquedas por mas vistos recientes. 100 unidades cada una. ---
    #
    # publishedAfter es obligatorio: sin el, order=viewCount devuelve exitos
    # historicos que ya se viralizaron hace meses y nunca cambian de un dia para
    # otro. Con el, la lista si rota y trae videos que estan subiendo AHORA.
    desde = (momento - timedelta(days=DIAS_VENTANA_BUSQUEDA)) \
        .strftime("%Y-%m-%dT%H:%M:%SZ")

    # Rotacion diaria del vocabulario: cada consulta cuesta 100 unidades, asi que
    # se corre una tajada por dia y en una semana se cubre la lista completa.
    consultas = cargar_consultas()
    dia = int(momento.strftime("%j"))
    inicio = (dia * CONSULTAS_POR_DIA) % len(consultas)
    tajada = [consultas[(inicio + i) % len(consultas)]
              for i in range(min(CONSULTAS_POR_DIA, len(consultas)))]

    ids_busqueda = []
    rastro = []
    for q in tajada:
        if not cuota.alcanza("search.list"):
            print("   ! sin cuota para mas busquedas")
            break
        r = ejecutar(yt.search().list(
            part="snippet", q=q, type="video", order="viewCount",
            publishedAfter=desde, regionCode=REGION, relevanceLanguage="es",
            maxResults=50), cuota, "search.list", q)
        if not r:
            continue
        ids = [it["id"]["videoId"] for it in r.get("items", [])
               if "videoId" in it.get("id", {})]
        print("   busqueda '%-32s': %d videos" % (q[:32], len(ids)))
        ids_busqueda.extend(ids)
        rastro.extend({"momento_utc": iso(momento), "consulta": q,
                       "posicion": i + 1, "video_id": vid}
                      for i, vid in enumerate(ids))
    anexar(rastro, BITACORA_BUSQUEDAS, COLS_BUSQUEDA)

    if ids_busqueda:
        items = leer_videos(yt, ids_busqueda, cuota, "carril B busqueda")
        n, c, b = registrar(items, videos, canales, momento, "busqueda")
        print("   de las busquedas: %d videos nuevos, %d de belleza" % (n, b))
        nuevos += n
        cohorte += c
        belleza += b

    return nuevos, cohorte, belleza


def canales_nuevos(yt, videos, canales, cuota, momento):
    """Da de alta los canales que aparecieron por el carril B.

    Un canal que asoma en tendencias o en los mas vistos y no estaba en el radar
    es exactamente lo que el descubrimiento debe aportar: desde manana su flujo
    de publicaciones entra al carril A y produce cohorte con t0 limpio.
    """
    faltantes = sorted({str(v["canal_id"]) for v in videos.values()
                        if v.get("canal_id") and str(v["canal_id"]) not in canales})
    if not faltantes:
        return 0
    altas = 0
    for i in range(0, len(faltantes), 50):
        r = ejecutar(yt.channels().list(
            part="snippet,statistics,contentDetails", id=",".join(faltantes[i:i + 50])),
            cuota, "channels.list", "altas de canal")
        if not r:
            if cuota.agotada:
                break
            continue
        for c in r.get("items", []):
            sn, st = c["snippet"], c.get("statistics", {})
            if sn.get("customUrl", "") in EXCLUIR_HANDLES:
                continue
            canales[c["id"]] = {
                "canal_id": c["id"], "canal": sn.get("title"),
                "handle": sn.get("customUrl", ""),
                "pais_declarado": sn.get("country", ""),
                "uploads": c["contentDetails"]["relatedPlaylists"].get("uploads", ""),
                "descripcion": (sn.get("description") or "")[:600],
                "creado": sn.get("publishedAt", ""),
                "origen": "descubrimiento",
                "primera_aparicion_utc": iso(momento),
                # Entra al MARCO solo si el video que lo delato es de belleza.
                # No es un filtro sobre el video (ese ya quedo registrado y se
                # sigue observando): es la decision de si vale la pena mirarle
                # las subidas todos los dias. recalcular_cohorte lo confirma o
                # lo corrige en cuanto haya mas evidencia.
                "en_cohorte": "SI" if any(
                    texto(v.get("es_belleza")) == "SI" for v in videos.values()
                    if str(v.get("canal_id")) == c["id"]) else "NO",
                "suscriptores_ultimo": st.get("subscriberCount"),
                "videos_ultimo": st.get("videoCount"),
                "pct_belleza": pd.NA, "n_videos_evaluados": pd.NA,
                "senal_colombia": "SI" if (sn.get("country") == "CO"
                                           or es_belleza(sn.get("description"))) else "",
                "en_cohorte_manual": "",
                "colombia_manual": "",
            }
            nuevo = canales[c["id"]]
            nuevo["colombia"] = colombia_de(
                nuevo, [texto(v.get("titulo")) for v in videos.values()
                        if str(v.get("canal_id")) == c["id"]])
            if nuevo["colombia"] == "NO":
                nuevo["en_cohorte"] = "NO"
            altas += 1
    return altas


# ===========================================================================
# OBSERVACION
# ===========================================================================

COLS_OBS_VIDEO = ["video_id", "momento_utc", "horas_desde_publicacion",
                  "vistas", "likes", "comentarios", "hash_meta"]
COLS_CAMBIO_META = ["video_id", "momento_utc", "titulo", "descripcion", "tags",
                    "hash_meta_anterior", "hash_meta_nuevo"]
COLS_OBS_CANAL = ["canal_id", "momento_utc", "suscriptores", "suscriptores_ocultos",
                  "videos_publicados", "vistas_totales", "precision_suscriptores"]


def observar_videos(yt, videos, ids, cuota, momento):
    """Foto de los contadores crudos. Nada derivado: eso se recalcula despues."""
    items = leer_videos(yt, ids, cuota, "observacion")
    obs, cambios, vistos = [], [], set()

    for it in items:
        vid, sn = it["id"], it["snippet"]
        st = it.get("statistics", {})
        reg = videos.get(vid)
        if reg is None:
            continue
        vistos.add(vid)
        pub = leer_utc(reg["publicado_utc"])
        horas = (momento - pub).total_seconds() / 3600.0 if pub else None
        vistas = int(st["viewCount"]) if "viewCount" in st else None

        tags = json.dumps(sn.get("tags", []), ensure_ascii=False)
        h = hash_meta(sn.get("title"), sn.get("description"), tags)
        if h != reg.get("hash_meta"):
            # El creador edito titulo, descripcion o tags. Se guarda el cambio:
            # reescribir el titulo de un video que no despego es una intervencion
            # observable y puede ser una variable interesante.
            cambios.append({
                "video_id": vid, "momento_utc": iso(momento),
                "titulo": sn.get("title"), "descripcion": sn.get("description"),
                "tags": tags, "hash_meta_anterior": reg.get("hash_meta"),
                "hash_meta_nuevo": h,
            })
            reg["hash_meta"] = h
            reg["titulo"] = sn.get("title")

        obs.append({
            "video_id": vid, "momento_utc": iso(momento),
            "horas_desde_publicacion": round(horas, 3) if horas is not None else None,
            "vistas": vistas,
            "likes": int(st["likeCount"]) if "likeCount" in st else None,
            "comentarios": int(st["commentCount"]) if "commentCount" in st else None,
            "hash_meta": h,
        })

        # Rastro para la regla de apagado. La velocidad se guarda aqui solo como
        # estado interno del recolector, no como dato: el dato es obs_videos.csv.
        ant_vistas = reg.get("vistas_ultima")
        ant_mom = leer_utc(reg.get("ultima_obs_utc"))
        if vistas is not None and ant_mom and pd.notna(ant_vistas):
            dh = (momento - ant_mom).total_seconds() / 3600.0
            if dh > 0.5:
                vph = (vistas - float(ant_vistas)) / dh
                pico = float(reg.get("pico_delta_vph") or 0)
                if vph > pico:
                    reg["pico_delta_vph"] = round(vph, 2)
                    reg["obs_apagado"] = 0
                elif vph < pico * FRACCION_PICO_APAGADO:
                    reg["obs_apagado"] = int(reg.get("obs_apagado") or 0) + 1
                else:
                    reg["obs_apagado"] = 0
        reg["vistas_ultima"] = vistas
        reg["ultima_obs_utc"] = iso(momento)
        reg["n_obs"] = int(reg.get("n_obs") or 0) + 1

    # Un video pedido que la API no devuelve fue borrado o puesto en privado.
    # Solo se marca si la corrida no se corto por cuota, para no confundir
    # "no alcance a pedirlo" con "ya no existe".
    if not cuota.agotada:
        for vid in ids:
            if vid not in vistos and vid in videos:
                reg = videos[vid]
                if reg["estado"] == "activo":
                    reg["estado"] = "desaparecido"
                    reg["motivo_cierre"] = "la API dejo de devolverlo (borrado o privado)"

    anexar(obs, OBS_VIDEOS, COLS_OBS_VIDEO)
    anexar(cambios, CAMBIOS_META, COLS_CAMBIO_META)
    return len(obs), len(cambios)


def observar_canales(yt, canales, cuota, momento):
    ids = list(canales.keys())
    obs = []
    for i in range(0, len(ids), 50):
        r = ejecutar(yt.channels().list(
            part="snippet,statistics", id=",".join(ids[i:i + 50])),
            cuota, "channels.list", "foto de canales")
        if not r:
            if cuota.agotada:
                break
            continue
        for c in r.get("items", []):
            st = c.get("statistics", {})
            oculto = st.get("hiddenSubscriberCount", False)
            subs = None if oculto else int(st.get("subscriberCount", 0))
            obs.append({
                "canal_id": c["id"], "momento_utc": iso(momento),
                "suscriptores": subs,
                "suscriptores_ocultos": "SI" if oculto else "NO",
                "videos_publicados": int(st.get("videoCount", 0)),
                "vistas_totales": int(st.get("viewCount", 0)),
                "precision_suscriptores": paso_de_redondeo(subs),
            })
            if c["id"] in canales:
                canales[c["id"]]["suscriptores_ultimo"] = subs
                canales[c["id"]]["videos_ultimo"] = st.get("videoCount")
    anexar(obs, OBS_CANALES, COLS_OBS_CANAL)
    return len(obs)


# ===========================================================================
# COMENTARIOS
# ===========================================================================

COLS_COMENTARIO = ["comentario_id", "video_id", "canal_id_video", "es_respuesta",
                   "padre_id", "autor", "autor_canal_id", "texto",
                   "publicado_utc", "actualizado_utc", "primera_obs_utc",
                   "likes_primera_obs", "horas_video_al_comentar"]
COLS_OBS_COMENTARIO = ["comentario_id", "momento_utc", "likes", "respuestas"]


def _fila_comentario(sn, cid, vid, canal_video, momento, pub_video, es_resp, padre):
    pub = leer_utc(sn.get("publishedAt"))
    horas = ""
    if pub and pub_video:
        horas = round((pub - pub_video).total_seconds() / 3600.0, 3)
    return {
        "comentario_id": cid, "video_id": vid, "canal_id_video": canal_video,
        "es_respuesta": "SI" if es_resp else "NO", "padre_id": padre or "",
        "autor": sn.get("authorDisplayName", ""),
        "autor_canal_id": (sn.get("authorChannelId") or {}).get("value", ""),
        "texto": sn.get("textOriginal", ""),
        "publicado_utc": iso(pub) if pub else "",
        "actualizado_utc": sn.get("updatedAt", ""),
        "primera_obs_utc": iso(momento),
        "likes_primera_obs": sn.get("likeCount", 0),
        # A que altura de la vida del video llego este comentario. Es la columna
        # que permite estudiar la NARRATIVA en el tiempo y no solo su contenido:
        # lo que se dice a las 3 horas no es lo que se dice a los 10 dias.
        "horas_video_al_comentar": horas,
    }


def recolectar_comentarios(yt, videos, seleccion, cuota, momento, paginas):
    """Captura comentarios de forma incremental.

    order='time' devuelve primero los mas nuevos, asi que se pagina mientras la
    pagina siga trayendo comentarios posteriores al ultimo ya capturado de ese
    video. Eso recoge todo el flujo nuevo sin releer el historico completo.
    """
    estado = {}
    if os.path.exists(EST_COMENTARIOS):
        try:
            e = pd.read_csv(EST_COMENTARIOS, dtype={"comentario_id": str})
            estado = {str(r.comentario_id): (int(r.likes), int(r.respuestas))
                      for r in e.itertuples()}
        except Exception:
            estado = {}

    nuevos, obs, tocados, sin_comentarios = [], [], 0, 0
    por_video = collections.Counter()

    def anotar(cid, likes, resp):
        """Escribe una observacion solo si el comentario es nuevo o cambio.

        Escribir una fila por comentario y por corrida multiplicaria el archivo
        por 60 sin agregar informacion.
        """
        if cid not in estado or estado[cid] != (likes, resp):
            estado[cid] = (likes, resp)
            obs.append({"comentario_id": cid, "momento_utc": iso(momento),
                        "likes": likes, "respuestas": resp})
            return True
        return False

    for vid in seleccion:
        if cuota.agotada or not cuota.alcanza("commentThreads.list"):
            print("   ! sin cuota, se cortan los comentarios")
            break
        reg = videos[vid]
        pub_video = leer_utc(reg["publicado_utc"])
        tope = leer_utc(reg.get("ultimo_comentario_utc"))
        mas_nuevo = tope
        token, pagina, hubo = None, 0, False

        while pagina < paginas:
            r = ejecutar(yt.commentThreads().list(
                part="snippet,replies", videoId=vid, maxResults=100,
                order="time", textFormat="plainText", pageToken=token),
                cuota, "commentThreads.list", vid)
            if not r:
                if pagina == 0:
                    sin_comentarios += 1
                break
            hubo = True
            pagina += 1
            todos_nuevos = True

            for hilo in r.get("items", []):
                top = hilo["snippet"]["topLevelComment"]
                sn, cid = top["snippet"], top["id"]
                pub = leer_utc(sn.get("publishedAt"))
                if pub and (mas_nuevo is None or pub > mas_nuevo):
                    mas_nuevo = pub
                if tope and pub and pub <= tope:
                    todos_nuevos = False

                likes = sn.get("likeCount", 0)
                resp = hilo["snippet"].get("totalReplyCount", 0)
                if cid not in estado:
                    nuevos.append(_fila_comentario(sn, cid, vid, reg["canal_id"],
                                                   momento, pub_video, False, ""))
                    por_video[vid] += 1
                anotar(cid, likes, resp)

                for rp in (hilo.get("replies", {}) or {}).get("comments", []):
                    rsn, rid = rp["snippet"], rp["id"]
                    if rid not in estado:
                        nuevos.append(_fila_comentario(rsn, rid, vid, reg["canal_id"],
                                                       momento, pub_video, True, cid))
                        por_video[vid] += 1
                    anotar(rid, rsn.get("likeCount", 0), 0)

            token = r.get("nextPageToken")
            # Si la pagina ya trajo comentarios conocidos, lo nuevo se acabo.
            if not token or (tope and not todos_nuevos):
                break

        if hubo:
            tocados += 1
            if mas_nuevo:
                reg["ultimo_comentario_utc"] = iso(mas_nuevo)
            reg["comentarios_capturados"] = (int(reg.get("comentarios_capturados") or 0)
                                             + por_video[vid])

    anexar(nuevos, COMENTARIOS, COLS_COMENTARIO)
    anexar(obs, OBS_COMENTARIOS, COLS_OBS_COMENTARIO)

    if estado:
        guardar_maestro(
            pd.DataFrame([{"comentario_id": k, "likes": v[0], "respuestas": v[1]}
                          for k, v in estado.items()]), EST_COMENTARIOS)

    return len(nuevos), len(obs), tocados, sin_comentarios


def elegir_para_comentarios(videos, momento, tope):
    """A que videos se les leen los comentarios cuando no alcanza para todos.

    Es el unico sitio donde la marca es_belleza SI filtra al recolectar, y es
    porque aqui la cuota si duele: leer comentarios cuesta ~1,6 unidades por
    video, mil veces mas que observar sus vistas. Gastarla en un video de bromas
    seria tirarla.

    Orden: primero los de belleza recien nacidos (su narrativa temprana no se
    recupera), despues el resto de los de belleza por trafico, y de ultimo los
    demas, si sobra.
    """
    def edad(v):
        pub = leer_utc(v["publicado_utc"])
        return (momento - pub).total_seconds() / 3600.0 if pub else 1e9

    def vistas(v):
        x = v.get("vistas_ultima")
        try:
            return float(x) if pd.notna(x) else 0.0
        except (TypeError, ValueError):
            return 0.0

    activos = [v for v in videos.values() if v["estado"] == "activo"]
    bellos = [v for v in activos if texto(v.get("es_belleza")) == "SI"]
    otros = [v for v in activos if texto(v.get("es_belleza")) != "SI"]

    calientes = sorted((v for v in bellos if edad(v) <= EDAD_CALIENTE_H), key=edad)
    tibios = sorted((v for v in bellos if edad(v) > EDAD_CALIENTE_H),
                    key=lambda v: -vistas(v))
    sobras = sorted((v for v in otros if edad(v) <= EDAD_CALIENTE_H), key=edad)
    return [v["video_id"] for v in (calientes + tibios + sobras)][:tope]


# ===========================================================================
# CIERRE Y EXPULSION
# ===========================================================================

def actualizar_estados(videos, momento):
    """Cierra videos que ya cumplieron su ciclo.

    La expulsion NO es por cuota: seguir 5.000 videos cuesta 100 unidades al dia.
    Es por diseno de cohorte. Un video se cierra cuando paso el horizonte de
    seguimiento Y lleva OBS_APAGADO observaciones creciendo por debajo de la
    FRACCION_PICO_APAGADO de su propio pico. Si sigue acelerando se queda,
    sin importar la edad.
    """
    cerrados = 0
    for v in videos.values():
        if v["estado"] != "activo":
            continue
        pub = leer_utc(v["publicado_utc"])
        if pub is None:
            continue
        edad_d = (momento - pub).total_seconds() / 86400.0
        if edad_d < HORIZONTE_SEGUIMIENTO_D:
            continue
        if int(v.get("obs_apagado") or 0) >= OBS_APAGADO:
            v["estado"] = "cerrado"
            v["motivo_cierre"] = "horizonte cumplido y crecimiento apagado"
            cerrados += 1
        elif edad_d > HORIZONTE_SEGUIMIENTO_D * 3:
            v["estado"] = "cerrado"
            v["motivo_cierre"] = "edad maxima de seguimiento"
            cerrados += 1

    # Techo de seguridad: si aun asi hay demasiados activos, se sueltan los mas
    # viejos y mas lentos primero. Los calientes nunca se sueltan.
    activos = [v for v in videos.values() if v["estado"] == "activo"]
    if len(activos) > MAX_ACTIVOS:
        def prioridad(v):
            pub = leer_utc(v["publicado_utc"])
            edad_h = (momento - pub).total_seconds() / 3600.0 if pub else 1e9
            if edad_h <= EDAD_CALIENTE_H:
                return (0, edad_h)
            return (1, -float(v.get("pico_delta_vph") or 0))
        activos.sort(key=prioridad)
        for v in activos[MAX_ACTIVOS:]:
            v["estado"] = "expulsado"
            v["motivo_cierre"] = "techo de %d activos" % MAX_ACTIVOS
            cerrados += 1
    return cerrados


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    ap = argparse.ArgumentParser(description="Recolector de cohorte")
    ap.add_argument("--rapido", action="store_true",
                    help="solo re-observa los videos calientes (cada 6 h)")
    ap.add_argument("--profundo", action="store_true",
                    help="pagina comentarios a fondo (una vez por semana)")
    ap.add_argument("--base", action="store_true",
                    help="fuerza la toma de linea base de los canales")
    ap.add_argument("--log", action="store_true",
                    help="escribe la salida en datos/log_recolector.txt "
                         "(lo usan las tareas programadas)")
    ap.add_argument("--sin-comentarios", action="store_true")
    ap.add_argument("--sin-descubrimiento", action="store_true")
    ap.add_argument("--presupuesto", type=int, default=PRESUPUESTO_DIARIO)
    args = ap.parse_args()

    if not os.path.isdir(DATOS):
        os.makedirs(DATOS)

    if args.log:
        # Las tareas programadas corren con pythonw.exe, que no tiene consola:
        # sin esto la salida se perderia y no habria como saber que paso.
        # Se recorta el log si crecio demasiado (4 corridas al dia por 3 meses).
        try:
            if os.path.exists(LOG) and os.path.getsize(LOG) > 5_000_000:
                with io.open(LOG, encoding="utf-8", errors="replace") as fh:
                    cola = fh.readlines()[-2000:]
                with io.open(LOG, "w", encoding="utf-8") as fh:
                    fh.writelines(cola)
        except OSError:
            pass
        salida = io.open(LOG, "a", encoding="utf-8", errors="replace")
        sys.stdout = sys.stderr = salida

    modo = "rapido" if args.rapido else ("profundo" if args.profundo else "completo")
    momento = ahora()

    print("=" * 74)
    print("RECOLECTOR DE COHORTE  [%s]  %s UTC"
          % (modo, momento.strftime("%Y-%m-%d %H:%M")))
    print("=" * 74)

    cuota = Cuota(args.presupuesto, modo)
    print("cuota: %d de %d ya gastadas hoy (dia de cuota %s)"
          % (cuota.gastado_antes, cuota.presupuesto, cuota.dia))
    if cuota.libre < 50:
        sys.exit("Sin cuota util para hoy. Vuelve manana o sube --presupuesto.")

    if not tomar_candado():
        return

    yt = cliente()
    videos = cargar_maestro(REG_VIDEOS, COLS_REG_VIDEO, "video_id")
    canales = cargar_maestro(REG_CANALES, COLS_REG_CANAL, "canal_id")
    print("registro actual: %d videos, %d canales" % (len(videos), len(canales)))

    # La marca de tema se rehace en cada corrida: si el vocabulario cambio,
    # el historico completo se re-evalua sin volver a pedir nada a la API.
    n_marcas = completar_marcas(videos)
    if n_marcas:
        print("marcas de tema recalculadas: %d videos" % n_marcas)
    n_bel = sum(1 for v in videos.values() if v.get("es_belleza") == "SI")
    print("videos marcados de belleza: %d de %d (%.0f%%)"
          % (n_bel, len(videos), 100.0 * n_bel / max(1, len(videos))))

    ids_por_canal = {}
    hay_base = False

    try:
        if not args.rapido:
            print("\n--- semilla de canales ---")
            n, a = sembrar_canales(canales)
            print("   nuevos desde la semilla: %d | actualizados: %d" % (n, a))

            # Se decide a quien seguir ANTES de gastar cuota revisandolos: no
            # tiene sentido leer todos los dias las subidas de un periodico.
            # Solo en la completa: la rapida usa la cohorte ya decidida.
            dentro, fuera, dudosos = recalcular_cohorte(videos, canales)
            print("   filtro de tema -> se siguen %d canales, %d quedan fuera%s"
                  % (dentro, fuera,
                     " (%d sin evidencia todavia)" % dudosos if dudosos else ""))

        # --- Carril A: en TODAS las corridas ---
        # Antes vivia dentro del `if not args.rapido`, y por eso un video
        # publicado a las 08:00 no se descubria hasta las 07:00 del dia
        # siguiente. Ver la nota del carril A en el encabezado: esto define a que
        # edad conocemos cada video, o sea si la variable predictora de la tesis
        # es medicion o reconstruccion.
        if args.rapido:
            # En la rapida no hay carril B con el que competir, pero la
            # observacion sigue siendo lo irremplazable: se aparta ANTES de
            # gastar en descubrir. El +100 cubre de sobra los videos nuevos que
            # este mismo carril va a encontrar (1 unidad por cada 50).
            n_cal = sum(1 for v in videos.values() if es_caliente(v, momento))
            cuota.reservar(-(-n_cal // 50) + 100,
                           "observar %d videos calientes" % n_cal)

        print("\n--- carril A: cohorte (videos frescos de los canales seguidos) ---")
        na, ca, ids_por_canal = carril_a(yt, videos, canales, cuota, momento)
        print("   registrados: %d | con t0 limpio: %d" % (na, ca))

        if args.rapido:
            cuota.liberar()

        if not args.rapido:
            hay_base = args.base or toca_linea_base(momento)

            # Se aparta la cuota de lo irremplazable ANTES de gastar en
            # busquedas: si un dia no alcanza, lo que se corta es el
            # descubrimiento, no la medicion.
            n_act = sum(1 for v in videos.values() if v["estado"] == "activo")
            reserva = (-(-n_act // 50) + -(-len(canales) // 50) + 100)
            if hay_base:
                reserva += -(-sum(len(x) for x in ids_por_canal.values()) // 50)
            cuota.reservar(reserva, "medir %d videos y %d canales%s"
                           % (n_act, len(canales),
                              " y tomar la linea base" if hay_base else ""))

            if not args.sin_descubrimiento:
                print("\n--- carril B: descubrimiento (los mas vistos de hoy) ---")
                nb, cb, bb = carril_b(yt, videos, canales, cuota, momento)
                print("   registrados: %d | con t0 limpio: %d | marcados de "
                      "belleza: %d" % (nb, cb, bb))
                altas = canales_nuevos(yt, videos, canales, cuota, momento)
                print("   canales nuevos que entran al carril A manana:", altas)

            cuota.liberar()

        # --- Observacion ---
        print("\n--- observacion ---")
        activos = [v for v in videos.values() if v["estado"] == "activo"]
        if args.rapido:
            # Incluye los que el carril A acaba de registrar: un video recien
            # publicado es caliente por definicion, asi que su primera lectura
            # real ocurre en esta misma corrida.
            objetivo = [v["video_id"] for v in activos if es_caliente(v, momento)]
            print("   modo rapido: solo los %d videos calientes (<%dh)"
                  % (len(objetivo), EDAD_CALIENTE_H))
        else:
            objetivo = [v["video_id"] for v in activos]
            print("   videos activos a observar:", len(objetivo))

        n_obs, n_cambios = observar_videos(yt, videos, objetivo, cuota, momento)
        print("   observaciones guardadas: %d | ediciones de metadatos: %d"
              % (n_obs, n_cambios))

        if not args.rapido:
            print("   canales fotografiados:",
                  observar_canales(yt, canales, cuota, momento))

            if hay_base:
                print("\n--- linea base de los canales (semanal) ---")
                nf, nc = linea_base(yt, ids_por_canal, cuota, momento)
                print("   %d videos leidos de %d canales" % (nf, nc))

        # --- Comentarios ---
        if not args.sin_comentarios and not cuota.agotada:
            print("\n--- comentarios ---")
            # El techo real lo pone la cuota que sobro, no la constante: asi la
            # captura de texto usa todo lo que queda del dia en vez de cortarse
            # en un numero fijo, y se ve en pantalla cuando la cuota es el limite.
            techo = MAX_VIDEOS_COMENTARIOS_RAPIDO if args.rapido else MAX_VIDEOS_COMENTARIOS
            por_cuota = int(max(0, cuota.libre - 100) / COSTO_MEDIO_COMENTARIOS)
            tope = min(techo, por_cuota)
            if por_cuota < techo:
                print("   limita la CUOTA: alcanza para ~%d videos (techo %d)"
                      % (por_cuota, techo))
            paginas = PAGINAS_COMENTARIOS_PROFUNDO if args.profundo else PAGINAS_COMENTARIOS
            # Los comentarios son lo caro: no se gastan en creadores de otro pais.
            fuera_pais = {cid for cid, c in canales.items()
                          if texto(c.get("colombia")) == "NO"}
            sel = elegir_para_comentarios(
                {k: v for k, v in videos.items()
                 if str(v.get("canal_id")) not in fuera_pais}, momento, tope)
            calientes = sum(1 for v in videos.values() if v["estado"] == "activo"
                            and leer_utc(v["publicado_utc"])
                            and (momento - leer_utc(v["publicado_utc"])).total_seconds()
                            / 3600.0 <= EDAD_CALIENTE_H)
            print("   videos elegidos: %d de %d calientes (hasta %d paginas c/u)"
                  % (len(sel), calientes, paginas))
            nc, oc, tv, sc = recolectar_comentarios(yt, videos, sel, cuota,
                                                    momento, paginas)
            print("   comentarios nuevos: %d | cambios de likes anotados: %d" % (nc, oc))
            print("   videos con comentarios: %d | sin comentarios o cerrados: %d"
                  % (tv, sc))

        # --- Cierre de ciclo ---
        if not args.rapido:
            print("\n--- cierre ---")
            print("   videos cerrados o expulsados:",
                  actualizar_estados(videos, momento))
            # Con los titulos de hoy la evidencia de tema mejoro: se vuelve a
            # decidir a quien seguir, para que el proximo carril A ya lo use
            # (la rapida de las 13:00, no manana).
            dentro, fuera, dudosos = recalcular_cohorte(videos, canales)
            print("   filtro de tema al cierre -> %d canales dentro, %d fuera"
                  % (dentro, fuera))

    finally:
        # Pase lo que pase, los registros maestros y la bitacora se guardan: lo
        # ya escrito en las bitacoras no debe quedar sin su contraparte.
        if videos:
            guardar_maestro(pd.DataFrame(list(videos.values()),
                                         columns=COLS_REG_VIDEO), REG_VIDEOS)
        if canales:
            guardar_maestro(pd.DataFrame(list(canales.values()),
                                         columns=COLS_REG_CANAL), REG_CANALES)
        cuota.volcar()
        soltar_candado()

    # --- Resumen ---
    est = collections.Counter(v["estado"] for v in videos.values())
    coh = [v for v in videos.values() if v["en_cohorte"] == "SI"]
    shorts = sum(1 for v in coh if v["es_short"] == "SI")
    print("\n" + "=" * 74)
    print("REGISTRO: %d videos | %d en cohorte con t0 limpio (%d shorts)"
          % (len(videos), len(coh), shorts))
    print("estados : " + ", ".join("%s=%d" % kv for kv in sorted(est.items())))
    pcts = pd.to_numeric(pd.Series([c.get("pct_belleza") for c in canales.values()]),
                         errors="coerce").dropna()
    print("canales : %d (%d en cohorte)"
          % (len(canales),
             sum(1 for c in canales.values() if str(c.get("en_cohorte")) == "SI")))
    pais = collections.Counter(texto(c.get("colombia")) or "?" for c in canales.values())
    print("          colombia: SI=%d | DUDOSO=%d | NO=%d | revisados por Valen: %d"
          % (pais["SI"], pais["DUDOSO"], pais["NO"],
             sum(1 for c in canales.values() if texto(c.get("colombia_manual")))))
    if len(pcts):
        print("          belleza: mediana %.0f%% | con 0%%: %d | manuales: %d"
              % (pcts.median(), int((pcts == 0).sum()),
                 sum(1 for c in canales.values()
                     if str(c.get("en_cohorte_manual") or "").upper() in ("SI", "NO"))))
    print("cuota   : %d unidades en esta corrida | %d/%d en el dia"
          % (cuota.gastado, cuota.total, cuota.presupuesto))
    if cuota.agotada:
        print("AVISO: la corrida se corto por cuota. Lo recolectado ya esta guardado.")
    print("=" * 74)


if __name__ == "__main__":
    main()
