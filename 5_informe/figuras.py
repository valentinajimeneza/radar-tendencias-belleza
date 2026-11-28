# Figuras de la v4. Se corre desde la raíz del proyecto con .venv:  python figuras.py <out_dir>
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator

OUT = sys.argv[1]
R = json.load(open(os.path.join(OUT, "resultados.json"), encoding="utf-8"))
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9CA3AF", "axes.linewidth": 0.7, "xtick.color": "#4B5563", "ytick.color": "#4B5563",
                     "axes.labelcolor": "#374151", "text.color": "#1F2937", "legend.frameon": False, "legend.fontsize": 7})
AZUL, NAR, AQUA, AMAR, MAG, GRIS, TINTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6B7280", "#1F2937"
CM = 1 / 2.54
DPI = 220

def num(x, d=0):
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")

def pct(x, d=0):
    return num(x, d) + " %"

def grid(ax, eje="y"):
    ax.grid(axis=eje, color="#E5E7EB", lw=0.6); ax.set_axisbelow(True)

def guardar(fig, nombre):
    fig.savefig(os.path.join(OUT, nombre), dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print("figura", nombre)

def log_ticks(ax, eje, valores, etiquetas=None):
    loc = FixedLocator(valores)
    et = etiquetas or [num(v) if v >= 1 else num(v, 1) for v in valores]
    if eje == "x":
        ax.xaxis.set_major_locator(loc); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels(et)
    else:
        ax.yaxis.set_major_locator(loc); ax.yaxis.set_minor_locator(NullLocator()); ax.set_yticklabels(et)

# =============== diagramas (mismo estilo que la Figura del diseño de la solución) ===============
LINEA = "#9CA3AF"
C = {"fuente": "#E5E7EB", "rec": "#DBEAFE", "crudo": "#E0E7FF", "der": "#EDE9FE", "eti": "#FCE7F3", "mod": "#DCFCE7", "uso": "#FEF3C7", "man": "#FFFFFF", "tarea": "#F3F4F6"}

def lienzo(W, H):
    fig = plt.figure(figsize=(W * CM, H * CM), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return fig, ax

def caja(ax, x, y, w, h, titulo, texto, color, estilo="-", ft=7.6, fx=6.6, dy=0.78):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=color, ec=LINEA, lw=0.9, ls=estilo))
    ax.text(x + w / 2, y + h - 0.32, titulo, ha="center", va="top", fontsize=ft, fontweight="bold", color=TINTA)
    if texto:
        ax.text(x + w / 2, y + h - dy, texto, ha="center", va="top", fontsize=fx, color=TINTA, linespacing=1.35)

def flecha(ax, x1, y1, x2, y2, texto=None, curva=0.0, dx=0.15, estilo="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=estilo, mutation_scale=9, lw=0.9, color=GRIS, ls=ls,
                                 connectionstyle=f"arc3,rad={curva}"))
    if texto:
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2, texto, fontsize=6.0, color=GRIS, style="italic", va="center")

def banda(ax, y, h, etiqueta):
    ax.text(0.35, y + h / 2, etiqueta, rotation=90, ha="center", va="center", fontsize=6.4, color=GRIS, fontweight="bold")
    ax.plot([0.75, 0.75], [y + 0.1, y + h - 0.1], color="#D1D5DB", lw=0.8)

def fig_arquitectura():
    W, H = 16, 14.4
    fig, ax = lienzo(W, H)
    banda(ax, 12.5, 1.85, "PROGRAMACIÓN")
    caja(ax, 4.0, 12.6, 8.6, 1.65, "Tareas programadas del sistema operativo",
         "07:00 corrida completa · 13:00, 19:00 y 01:00 corridas rápidas\nUn candado impide que dos corridas se solapen", C["tarea"])
    banda(ax, 4.9, 7.2, "RECOLECTOR · UNA CORRIDA")
    caja(ax, 1.0, 8.9, 3.0, 2.6, "Curaduría manual", "Lista semilla\n(174 canales)\nRevisión de país\nConsultas de\nbúsqueda", C["man"], estilo="--")
    caja(ax, 12.6, 6.3, 3.0, 4.6, "YouTube Data\nAPI v3", "\n\nplaylistItems.list\nsearch.list\nvideos.list\nchannels.list\ncommentThreads.list\n\n10.000 unidades\nal día", C["fuente"], dy=0.85)
    ax.add_patch(FancyBboxPatch((4.4, 4.95), 7.8, 7.1, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#F8FAFC", ec=LINEA, lw=0.9))
    ax.text(8.3, 11.9, "Recolector (programa en Python)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=TINTA)
    mods = [("1 · Cuota", "Presupuesto de 9.000 unidades al día; cobra cada consulta antes de hacerla", 11.4),
            ("2 · Carril A · cohorte", "Subidas de las creadoras seguidas; registra los videos de menos de 72 horas", 10.2),
            ("3 · Carril B · descubrimiento", "Tendencias de Colombia y búsquedas; los canales nuevos pasan al carril A", 9.0),
            ("4 · Lecturas · carril C", "Vistas, likes y comentarios de cada video activo; datos de los canales", 7.8),
            ("5 · Comentarios y línea base", "Comentarios de los videos de belleza; los lunes, últimos 20 videos por canal", 6.6)]
    for t, d, y in mods:
        ax.add_patch(FancyBboxPatch((4.7, y - 1.0), 7.2, 1.0, boxstyle="round,pad=0.02,rounding_size=0.12", fc=C["rec"], ec=LINEA, lw=0.7))
        ax.text(4.9, y - 0.17, t, ha="left", va="top", fontsize=6.6, fontweight="bold", color=TINTA)
        ax.text(4.9, y - 0.55, d, ha="left", va="top", fontsize=5.9, color=TINTA)
    ax.text(8.3, 5.08, "En cada corrida: clasificación de país de los canales y marca de belleza de los videos",
            ha="center", va="bottom", fontsize=5.8, color=GRIS, style="italic")
    flecha(ax, 8.3, 12.6, 8.3, 12.1)
    flecha(ax, 4.0, 10.2, 4.4, 10.2)
    flecha(ax, 12.2, 8.6, 12.6, 8.6, estilo="<|-|>")
    ax.text(12.4, 8.75, "consultas\ny respuestas", fontsize=5.6, color=GRIS, style="italic", ha="center", va="bottom")
    banda(ax, 2.4, 2.0, "ALMACENAMIENTO")
    caja(ax, 1.0, 2.5, 14.6, 1.8, "Bitácoras crudas en CSV: solo se agregan filas, nunca se reescriben",
         "Registro de videos · registro de canales · lecturas de videos · lecturas de canales · línea base\n"
         "comentarios con la hora de vida del video · cambios de metadatos · resultados de búsqueda · consumo de cuota · bitácora de corridas",
         C["crudo"])
    flecha(ax, 8.3, 4.95, 8.3, 4.35)
    banda(ax, 0.1, 1.6, "SIGUIENTE")
    caja(ax, 4.3, 0.2, 8.0, 1.35, "Derivación de la tabla de modelado", "Lee las bitácoras; no consulta la API ni escribe en ellas", C["der"], ft=7.0, fx=6.2, dy=0.7)
    flecha(ax, 8.3, 2.5, 8.3, 1.6, ls="--")
    guardar(fig, "fig_arquitectura.png")

def fig_diseno():
    W, H = 16, 21.2
    fig, ax = lienzo(W, H)
    X0 = 1.0
    banda(ax, 19.3, 1.5, "FUENTE")
    caja(ax, 4.3, 19.35, 8.0, 1.35, "YouTube Data API v3", "Conteos acumulados del momento · 10.000 unidades de cuota al día", C["fuente"])
    banda(ax, 14.9, 3.9, "RECOLECCIÓN\nOE1")
    caja(ax, X0, 16.85, 3.2, 1.75, "Curaduría manual", "Lista semilla (174 canales)\npaís de la creadora\nbúsquedas a medida", C["man"], estilo="--")
    caja(ax, X0 + 3.6, 16.25, 3.5, 2.35, "Carril A · Cohorte", "Videos nuevos (< 72 h)\nde las creadoras seguidas.\nAporta los casos que no\nse dispararon en vistas", C["rec"])
    caja(ax, X0 + 7.35, 16.25, 3.5, 2.35, "Carril B · Descubrimiento", "Tendencias de Colombia\n+ búsquedas por vistas\nde videos recientes.\nTrae creadoras nuevas", C["rec"])
    caja(ax, X0 + 11.1, 16.25, 3.5, 2.35, "Carril C · Alta frecuencia", "Relectura de todo video\ncon menos de 72 h\ncada ~6 horas.\nHistoria del primer día", C["rec"])
    flecha(ax, X0 + 3.2, 17.7, X0 + 3.6, 17.7); flecha(ax, 8.3, 19.35, 8.3, 18.65)
    flecha(ax, X0 + 7.35 + 1.75, 16.25, X0 + 3.6 + 1.75, 16.25, None, curva=-0.45)
    ax.text(8.3, 15.05, "las creadoras nuevas entran al marco del carril A", ha="center", fontsize=6.0, color=GRIS, style="italic")
    banda(ax, 12.65, 1.7, "ALMACENAMIENTO\nOE1")
    caja(ax, X0 + 1.0, 12.7, 12.6, 1.6, "Bitácoras crudas con marca de tiempo (nada derivado)",
         "Registro de videos y canales · lecturas de vistas, likes y comentarios · línea base semanal\n· comentarios con la hora de vida del video · cambios de título · consumo de cuota", C["crudo"])
    flecha(ax, 8.3, 14.85, 8.3, 14.35)
    banda(ax, 9.85, 2.1, "DERIVACIÓN\nOE1 Y OE2")
    caja(ax, X0 + 1.0, 9.9, 12.6, 2.0, "Tabla de modelado: una fila por video (sin consultar la API)",
         "Trayectoria a horas fijas sin extrapolar · \"lo normal\" de la creadora con lo que se sabía al predecir\nArranque = vistas a 24 h ÷ lo normal · Múltiplo = vistas a 14 días ÷ lo normal\nTemas del título y la descripción · frases en comentarios de las primeras 24 h", C["der"])
    flecha(ax, 8.3, 12.7, 8.3, 11.95)
    banda(ax, 6.7, 2.75, "ETIQUETADO\nOE3")
    caja(ax, X0 + 1.0, 6.75, 5.2, 2.65, "Se disparó en vistas", "Automática: múltiplo ≥ 5 y\n≥ 1.000 vistas a 14 días.\nLa calcula la derivación;\nnadie la asigna", C["eti"])
    # tendencia: tres pasos
    ax.add_patch(FancyBboxPatch((X0 + 6.6, 6.75), 8.0, 2.65, boxstyle="round,pad=0.02,rounding_size=0.18", fc=C["eti"], ec=LINEA, lw=0.9))
    ax.text(X0 + 10.6, 9.08, "Tendencia de belleza", ha="center", va="top", fontsize=7.6, fontweight="bold", color=TINTA)
    pasos = [("1 · Filtro", "≥ 3 veces lo\nnormal; el resto\nes NO sin revisar"),
             ("2 · Propuesta", "Modelo de lenguaje\ncon una guía:\nSI, NO o DUDA"),
             ("3 · Revisión", "La autora, a ciegas,\nen una muestra por\nestratos (amplia\ny estricta)")]
    for i, (t, d) in enumerate(pasos):
        x = X0 + 6.85 + i * 2.55
        ax.add_patch(FancyBboxPatch((x, 6.9), 2.35, 1.75, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec="#E5B8CF", lw=0.7))
        ax.text(x + 1.175, 8.52, t, ha="center", va="top", fontsize=6.4, fontweight="bold", color=TINTA)
        ax.text(x + 1.175, 8.12, d, ha="center", va="top", fontsize=5.7, color=TINTA, linespacing=1.25)
        if i < 2:
            flecha(ax, x + 2.35, 7.75, x + 2.55, 7.75)
    flecha(ax, 5.0, 9.9, 4.6, 9.45); flecha(ax, 11.6, 9.9, 12.0, 9.45)
    banda(ax, 3.7, 2.55, "MODELADO\nOE3 Y OE4")
    caja(ax, X0 + 1.0, 3.75, 12.6, 2.45, "Comité de cuatro modelos con las 29 señales de las primeras 24 horas",
         "Receta elegida con la etiqueta de tendencia propuesta y reutilizada para «se disparó en vistas»\n"
         "Partición temporal: aprendizaje 6-sep a 2-oct · prueba 2 a 20-oct · validación agrupada por creadora\n"
         "Referencias: regla simple (solo arranque), logística de 8 señales y regla de historial de la creadora\n"
         "Análisis descriptivo: el comité se reentrena con la etiqueta de la revisión manual", C["mod"])
    flecha(ax, 4.6, 6.75, 5.1, 6.25); flecha(ax, 12.0, 6.75, 11.5, 6.25)
    banda(ax, 0.2, 2.65, "USO\nOE5")
    caja(ax, X0 + 1.0, 0.25, 6.1, 2.55, "Prototipo: lista diaria", "El 10 % de los videos del día con\nmayor puntaje, con sus motivos,\nla confirmación a las 48 horas\ny el resultado a 14 días", C["uso"])
    caja(ax, X0 + 7.5, 0.25, 6.1, 2.55, "Descripción de temas", "Temas recurrentes entre creadoras\n(análisis retrospectivo; no se\nanticipan)", C["uso"])
    flecha(ax, 5.55, 3.75, 5.15, 2.85); flecha(ax, 11.05, 3.75, 11.45, 2.85)
    guardar(fig, "fig_diseno.png")

# =============== datos ===============
cre = pd.read_csv(os.path.join(OUT, "creadoras.csv"))
vid = pd.read_csv(os.path.join(OUT, "videos_pob.csv"))

def fig_vistas_creadora():
    m = cre.v14_mediana.clip(lower=1)
    fig, ax = plt.subplots(figsize=(14 * CM, 6.2 * CM))
    bins = np.logspace(0, 7, 36)
    ax.hist(m, bins=bins, color=AZUL, edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    log_ticks(ax, "x", [1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7], ["1", "10", "100", "1.000", "10.000", "100.000", "1 millón", "10 millones"])
    med = float(np.median(m))
    ax.axvline(med, color=TINTA, lw=0.9, ls="--")
    ax.text(med * 1.15, ax.get_ylim()[1] * 0.92, f"mediana de las creadoras: {num(med)} vistas", fontsize=6.6, va="top")
    ax.set_xlabel("Vistas a los 14 días (mediana de los videos de cada creadora, escala logarítmica)")
    ax.set_ylabel("Creadoras"); grid(ax)
    guardar(fig, "fig_vistas_creadora.png")
    return med

def fig_multiplo():
    m = vid.multiplo.dropna().clip(lower=0.01, upper=1000)
    fig, ax = plt.subplots(figsize=(14 * CM, 6.2 * CM))
    bins = np.logspace(-2, 3, 51)
    ax.hist(m, bins=bins, color="#9DBFEA", edgecolor="white", linewidth=0.6)
    ax.hist(m[m >= 3], bins=bins, color=AZUL, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    log_ticks(ax, "x", [0.01, 0.1, 1, 3, 5, 10, 100, 1000], ["0,01", "0,1", "1", "3", "5", "10", "100", "1.000"])
    ax.set_ylim(0, 760)
    for x in (1, 3, 5):
        ax.axvline(x, color=TINTA if x > 1 else GRIS, lw=0.9, ls="--")
    ax.text(14, 640, "Línea en 1: lo normal de la creadora", fontsize=6.4, ha="left", va="center", color=GRIS)
    ax.text(14, 575, f"Línea en 3: umbral de la etiqueta de tendencia ({pct(R['exploratorio']['mult_ge3'], 1)} de los videos)", fontsize=6.4, ha="left", va="center")
    ax.text(14, 510, f"Línea en 5: se disparó en vistas ({pct(R['exploratorio']['mult_ge5'], 1)} de los videos)", fontsize=6.4, ha="left", va="center")
    ax.set_xlabel("Múltiplo: vistas a los 14 días ÷ lo normal de la creadora (escala logarítmica)")
    ax.set_ylabel("Videos"); grid(ax)
    guardar(fig, "fig_multiplo.png")

def fig_concentracion():
    fig, ax = plt.subplots(figsize=(14 * CM, 6.6 * CM))
    n = len(cre)
    for col, color, et in [("videos", AZUL, "Videos"), ("tendencias", NAR, "Tendencias de belleza (etiqueta propuesta)")]:
        s = cre[col].sort_values(ascending=False).values
        y = np.concatenate([[0], np.cumsum(s) / s.sum() * 100]); x = np.arange(0, n + 1) / n * 100
        ax.plot(x, y, color=color, lw=2, label=et)
        i = int(round(0.10 * n))
        ax.plot([x[i]], [y[i]], "o", ms=5, color=color, mec="white", mew=1)
        ax.annotate(f"el 10 % de las creadoras reúne\nel {pct(y[i])} de " + ("los videos" if col == "videos" else "las tendencias"), (x[i], y[i]),
                    xytext=(x[i] + 6, y[i] - (14 if col == "videos" else -2)), fontsize=6.4, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.6))
    ax.plot([0, 100], [0, 100], color="#D1D5DB", lw=0.9, ls="--")
    ax.legend(loc="lower right", fontsize=6.6)
    ax.text(62, 56, "reparto parejo", fontsize=6.2, color=GRIS, rotation=22)
    ax.set_xlim(0, 100); ax.set_ylim(0, 103)
    ax.set_xlabel("Creadoras, ordenadas de más a menos (% acumulado)")
    ax.set_ylabel("% acumulado"); grid(ax, "both")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} %")); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} %"))
    guardar(fig, "fig_concentracion.png")

def fig_comentarios():
    cv = pd.read_csv(os.path.join(OUT, "coment_vistas.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(15 * CM, 6.4 * CM), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.38})
    p_ = R["comentarios_24h"]["pct"]; cats = list(p_.keys()); vals = [p_[k] for k in cats]
    a.bar(range(4), vals, color=AZUL, width=0.62)
    for i, v_ in enumerate(vals):
        a.text(i, v_ + 1.2, pct(v_, 1), ha="center", fontsize=6.8)
    a.set_xticks(range(4)); a.set_xticklabels(cats); a.set_ylim(0, 60)
    a.set_xlabel("Comentarios a las 24 horas"); a.set_ylabel("% de los videos"); grid(a)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} %"))
    a.set_title("(a) Videos según sus comentarios", loc="left", fontsize=7.4)
    c = cv[(cv.coment_24h > 0) & (cv.vistas_24h > 0)]
    b.scatter(c.vistas_24h, c.coment_24h, s=3, color=AZUL, alpha=0.25, lw=0)
    b.set_xscale("log"); b.set_yscale("log")
    xs = np.logspace(1, 7.3, 50)
    med = R["comentarios_24h"]["por_mil_vistas_mediana_con_coment"] / 1000
    b.plot(xs, xs * med, color=TINTA, lw=1, ls="--")
    b.text(2.2e5, 2.2e5 * med * 0.45, "1 comentario por\ncada 1.000 vistas\n(mediana)", fontsize=6.2, ha="left", va="top")
    log_ticks(b, "x", [10, 1e3, 1e5, 1e7], ["10", "1.000", "100.000", "10 mill."])
    log_ticks(b, "y", [1, 10, 100, 1e3, 1e4], ["1", "10", "100", "1.000", "10.000"])
    b.set_xlim(10, 3e7); b.set_ylim(0.8, 3e4)
    b.set_xlabel("Vistas a las 24 horas"); b.set_ylabel("Comentarios a las 24 horas"); grid(b, "both")
    b.set_title("(b) Comentarios frente a vistas (videos con al menos uno)", loc="left", fontsize=7.4)
    guardar(fig, "fig_comentarios.png")

def fig_importancia():
    d = pd.read_csv("modelado/resultados_4nov/elegido_que_usa.csv").sort_values("caida_ap")
    nombres = {"Arranque (vistas día 1 vs. lo normal)": "Arranque (vistas del primer día frente a lo normal)", "Palabras en comentarios del día 1": "Palabras en los comentarios del primer día", "Forma de la curva del día 1": "Forma de la curva del primer día", "Reacción del público (likes, comentarios)": "Reacción del público (likes y comentarios por vista)"}
    fig, ax = plt.subplots(figsize=(14 * CM, 6.0 * CM))
    y = np.arange(len(d))
    ax.barh(y, d.caida_ap, color=AZUL, height=0.62)
    for i, v_ in enumerate(d.caida_ap):
        ax.text(v_ + 0.005, i, num(v_, 2), va="center", fontsize=6.8)
    ax.set_yticks(y); ax.set_yticklabels([nombres.get(g, g) for g in d.grupo])
    ax.set_xlim(0, 0.37); ax.set_xlabel("Caída de la precisión promedio al desordenar el grupo de señales (periodo de prueba)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2))); grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    guardar(fig, "fig_importancia.png")
    print(d.to_string())

def fig_captura():
    cc = pd.read_csv(os.path.join(OUT, "curva_captura.csv"))
    fig, ax = plt.subplots(figsize=(14 * CM, 7.6 * CM))
    est = {"Comité elegido": (AZUL, 2.2), "Logística de 8 señales": (NAR, 1.6), "Regla de historial": (AQUA, 1.6), "Regla simple": (AMAR, 1.6)}
    lst = R["tendencia_lista"]; clave = {"Comité elegido": "comite", "Logística de 8 señales": "logistica", "Regla de historial": "historial", "Regla simple": "regla"}
    for k, (col, lw) in est.items():
        s = cc[cc.modelo == k]
        ax.plot(np.r_[0, s.revisado * 100], np.r_[0, s.capturado * 100], color=col, lw=lw, label=f"{k}: {lst[clave[k]]['en_lista']} de 62 en la lista del 10 %")
        y10 = lst[clave[k]]["en_lista"] / 62 * 100
        ax.plot([10], [y10], "o", ms=4.5, color=col, mec="white", mew=0.8)
        ys = float(np.interp(0.5, s.revisado, s.capturado) * 100)
    ax.plot([0, 50], [0, 50], color="#D1D5DB", lw=1, ls="--"); ax.text(41, 36, "azar", fontsize=6.4, color=GRIS, rotation=28)
    ax.axvline(10, color=GRIS, lw=0.8, ls=":")
    ax.text(10.6, 4, "lista del 10 %", fontsize=6.4, color=GRIS)
    ax.set_xlim(0, 50); ax.set_ylim(0, 102); ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=6.6)
    ax.set_xlabel("Videos revisados, de mayor a menor puntaje (% del periodo de prueba)")
    ax.set_ylabel("Tendencias capturadas (% de 62)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} %")); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} %"))
    grid(ax, "both")
    guardar(fig, "fig_captura.png")

def fig_adelanto():
    a_ = R["alcance_tend_prueba"]; horas = [6, 12, 24, 48, 72, 168, 336]
    med = [a_["mediana"][str(h)] * 100 for h in horas]; q1 = [a_["q25"][str(h)] * 100 for h in horas]; q3 = [a_["q75"][str(h)] * 100 for h in horas]
    rob = pd.read_csv("modelado/resultados_4nov/elegido_robustez.csv"); rob = rob[rob.situacion == "Todas"]
    fig = plt.figure(figsize=(16 * CM, 6.8 * CM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.8, 0.8], wspace=0.36)
    a = fig.add_subplot(gs[0]); b1 = fig.add_subplot(gs[1]); b2 = fig.add_subplot(gs[2], sharey=b1)
    a.fill_between(horas, q1, q3, color=AZUL, alpha=0.18, lw=0)
    a.plot(horas, med, color=AZUL, lw=2, marker="o", ms=3.5)
    a.set_xscale("log"); log_ticks(a, "x", horas, ["6", "12", "24", "48", "72", "7 d", "14 d"])
    for h in (24, 48, 72):
        a.axvline(h, color=GRIS, lw=0.7, ls=":")
    a.set_ylim(0, 102); a.set_xlim(5, 380)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} %"))
    a.set_xlabel("Horas de vida (escala logarítmica)"); a.set_ylabel("% del alcance a 14 días"); grid(a)
    a.set_title("(a) Alcance acumulado de una tendencia", loc="left", fontsize=7.4, pad=14, x=-0.12)
    a.text(370, 3, "mediana y rango intercuartílico\nde las 62 tendencias de la prueba", fontsize=5.9, color=GRIS, va="bottom", ha="right")
    h3 = [24, 48, 72]
    for ax_, preg, tit in [(b1, "despega", "Se disparó en vistas"), (b2, "tendencia", "Tendencia de belleza")]:
        r = rob[rob.pregunta == preg].set_index("horas").loc[h3]
        ax_.plot(h3, r.ap_comite, color=AZUL, lw=2, marker="o", ms=4, label="Comité")
        ax_.plot(h3, r.ap_regla, color=GRIS, lw=1.4, ls="--", marker="o", ms=3.5, mfc="white", label="Regla simple")
        for h, v_ in zip(h3, r.ap_comite):
            ax_.text(h, v_ + 0.04, num(v_, 2), fontsize=6.0, ha="center")
        for h, v_ in zip(h3, r.ap_regla):
            ax_.text(h, v_ - 0.075, num(v_, 2), fontsize=6.0, ha="center", color=GRIS)
        ax_.set_xticks(h3); ax_.set_xticklabels(["24 h", "48 h", "72 h"]); ax_.set_xlim(14, 82)
        ax_.set_ylim(0, 0.95); ax_.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 1)))
        ax_.set_title(tit, loc="left", fontsize=7.0, pad=4); grid(ax_); ax_.set_xlabel("Hora de predicción")
    b1.set_ylabel("Precisión promedio (prueba)")
    plt.setp(b2.get_yticklabels(), visible=False)
    b2.legend(loc="center right", fontsize=6.2, bbox_to_anchor=(1.0, 0.42))
    pos = b1.get_position()
    fig.text(pos.x0 - 0.02, 0.99, "(b) Precisión según la hora de predicción", fontsize=7.4, va="top")
    guardar(fig, "fig_adelanto.png")

def fig_temas():
    t = pd.read_csv("modelado/resultados_4nov/micro_temas_ventanas.csv", parse_dates=["ventana"])
    piv = t.pivot(index="tema", columns="ventana", values="creadoras_que_despegan").fillna(0)
    mic = t.pivot(index="tema", columns="ventana", values="micro_tendencia").fillna(False)
    orden = piv.sum(axis=1).sort_values(ascending=False).index
    piv, mic = piv.loc[orden], mic.loc[orden]
    meses = {9: "sep", 10: "oct", 11: "nov"}
    col_et = [f"{d:%d} {meses[d.month]} – {(d + pd.Timedelta(days=13)):%d} {meses[(d + pd.Timedelta(days=13)).month]}" for d in piv.columns]
    fig, ax = plt.subplots(figsize=(16 * CM, 14.2 * CM))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("az", ["#F1F0EE", "#D6E6F7", "#9CC3F0", "#4D93E6", "#1F5FB8", "#0B2F66"])
    vmax = piv.values.max()
    for i, tema in enumerate(piv.index):
        for j, c in enumerate(piv.columns):
            v_ = piv.loc[tema, c]
            ax.add_patch(Rectangle((j, i), 1, 1, fc=cmap(v_ / vmax), ec="white", lw=1.6))
            ax.text(j + 0.5, i + 0.5, int(v_), ha="center", va="center", fontsize=6.8, color="white" if v_ / vmax > 0.55 else TINTA)
            if mic.loc[tema, c]:
                ax.add_patch(Rectangle((j + 0.05, i + 0.07), 0.9, 0.86, fill=False, ec="#E8692E", lw=1.5))
    ax.set_xlim(0, piv.shape[1]); ax.set_ylim(piv.shape[0], 0)
    ax.set_xticks(np.arange(piv.shape[1]) + 0.5); ax.set_xticklabels(col_et, fontsize=6.4)
    ax.set_yticks(np.arange(piv.shape[0]) + 0.5); ax.set_yticklabels(piv.index, fontsize=6.8)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("Creadoras distintas con un video del tema que se disparó en vistas (≥ 5 veces lo normal)\npor ventana de 14 días de publicación",
                 loc="left", fontsize=7.8)
    guardar(fig, "fig_temas.png")
    print(piv.head(6).to_string())

def fig_funcionamiento():
    q = pd.read_csv("datos/bitacora_cuota.csv", usecols=["dia_cuota", "metodo", "costo"])
    q = q[(q.dia_cuota >= "2026-09-07") & (q.dia_cuota <= "2026-11-17")]
    dia = q.pivot_table(index="dia_cuota", columns="metodo", values="costo", aggfunc="sum").fillna(0)
    dia.index = pd.to_datetime(dia.index)
    orden = [("commentThreads.list", "Comentarios", AZUL), ("playlistItems.list", "Subidas de los canales (carril A)", NAR),
             ("search.list", "Búsquedas (carril B)", AQUA), ("videos.list", "Lecturas de videos", AMAR), ("channels.list", "Canales", MAG)]
    # video de ejemplo: tendencia de la prueba, no de la tienda, con primera lectura temprana y conversación
    pob = vid.merge(pd.read_pickle("modelado/datos_4nov/poblacion_24h.pkl")[["video_id", "horas_primera_obs", "coment_24h", "canal"]], on="video_id")
    cand = pob[(pob.periodo == "fresco") & (pob.etiqueta == "SI") & (pob.horas_primera_obs < 3) & (pob.coment_24h >= 15)
               & ~pob.canal.str.contains("Creadora 55", na=False) & pob.multiplo.between(6, 30)].sort_values("multiplo")
    ej = cand.iloc[len(cand) // 2]; vid_id = ej.video_id
    obs = []
    for ch in pd.read_csv("datos/obs_videos.csv", usecols=["video_id", "horas_desde_publicacion", "vistas"], chunksize=400000):
        obs.append(ch[ch.video_id == vid_id])
    obs = pd.concat(obs).sort_values("horas_desde_publicacion")
    com = []
    for ch in pd.read_csv("datos/comentarios.csv", usecols=["video_id", "horas_video_al_comentar"], chunksize=400000):
        com.append(ch[ch.video_id == vid_id])
    com = pd.concat(com).horas_video_al_comentar.dropna().sort_values()
    print("EJEMPLO", vid_id, "multiplo", round(ej.multiplo, 1), "lecturas", len(obs), "comentarios", len(com), "ref", ej.ref_modelo)
    fig = plt.figure(figsize=(15.5 * CM, 16 * CM))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 2.0], hspace=0.62)
    gs1 = gs0[1].subgridspec(2, 1, height_ratios=[1.3, 0.8], hspace=0.32)
    a = fig.add_subplot(gs0[0]); b = fig.add_subplot(gs1[0]); c = fig.add_subplot(gs1[1], sharex=b)
    base = np.zeros(len(dia))
    for m, et, col in orden:
        if m in dia:
            a.bar(dia.index, dia[m], bottom=base, color=col, width=0.85, label=et, lw=0); base += dia[m].values
    a.axhline(9000, color=TINTA, lw=0.8, ls="--"); a.text(dia.index[1], 9150, "presupuesto diario: 9.000 unidades", fontsize=6.2, va="bottom")
    a.set_ylim(0, 10500); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
    a.set_ylabel("Unidades de cuota"); grid(a)
    import matplotlib.dates as mdates
    a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{mdates.num2date(x):%d} {['', 'ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic'][mdates.num2date(x).month]}"))
    a.legend(ncol=3, fontsize=6.1, loc="upper left", bbox_to_anchor=(0, -0.16), handlelength=1, columnspacing=1)
    a.set_title("(a) Consumo diario de cuota por tipo de consulta, del 7 de septiembre al 17 de noviembre de 2026", loc="left", fontsize=7.4)
    o = obs[obs.horas_desde_publicacion <= 340]
    hh = np.r_[0, o.horas_desde_publicacion.values]; vv = np.r_[0, o.vistas.values]
    b.plot(hh, vv, color="#9DBFEA", lw=1.2, zorder=1)
    b.plot(o.horas_desde_publicacion, o.vistas, "o", ms=3.2, color=AZUL, mec="white", mew=0.5, zorder=2, label="lectura real")
    v24 = float(np.interp(24, hh, vv)); v336 = float(np.interp(336, hh, vv))
    b.plot([24], [v24], "D", ms=5.5, color=NAR, mec="white", mew=0.8, zorder=3)
    b.annotate(f"24 horas: {num(v24)} vistas\n(interpoladas entre dos lecturas)", (24, v24), xytext=(30, v24 * 0.18), fontsize=6.2,
               arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.6))
    b.plot([336], [v336], "D", ms=5.5, color=NAR, mec="white", mew=0.8, zorder=3)
    b.annotate(f"14 días: {num(v336)} vistas,\n{num(ej.multiplo, 1)} veces lo normal", (336, v336), xytext=(40, v336 * 0.98), fontsize=6.2, va="top",
               arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.6))
    b.axhline(ej.ref_modelo, color=GRIS, lw=0.8, ls="--"); b.text(1.1, ej.ref_modelo * 1.05, f"lo normal de la creadora: {num(ej.ref_modelo)} vistas", fontsize=6.1, color=GRIS, va="bottom")
    b.set_xscale("log"); b.set_xlim(1, 400)
    log_ticks(b, "x", [1, 3, 6, 12, 24, 48, 72, 168, 336], ["1", "3", "6", "12", "24", "48", "72", "7 d", "14 d"])
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v))); b.set_ylim(0, v336 * 1.12)
    b.set_ylabel("Vistas acumuladas"); grid(b)
    b.set_title(f"(b) Un video de la prueba que fue tendencia: {len(o)} lecturas de sus vistas", loc="left", fontsize=7.4)
    plt.setp(b.get_xticklabels(), visible=False)
    cc_ = com[com <= 340].values
    c.step(np.r_[0.5, cc_], np.r_[0, np.arange(1, len(cc_) + 1)], where="post", color=AZUL, lw=1.6)
    n24 = int((cc_ <= 24).sum())
    c.axvline(24, color=GRIS, lw=0.7, ls=":")
    c.text(26, n24, f"{n24} comentarios en las primeras 24 horas", fontsize=6.2, va="top")
    c.set_xlabel("Horas de vida del video (escala logarítmica)"); c.set_ylabel("Comentarios"); grid(c)
    c.set_title("(c) Comentarios del mismo video según la hora de vida en que llegaron", loc="left", fontsize=7.4)
    guardar(fig, "fig_funcionamiento.png")
    R["ejemplo"] = {"video_id": vid_id, "lecturas": int(len(o)), "v24": v24, "v336": v336, "multiplo": float(ej.multiplo), "ref": float(ej.ref_modelo),
                    "comentarios_24h": n24, "comentarios_total": int(len(cc_))}
    R["cuota_dia"] = {"mediana": float(dia.sum(axis=1).median()), "max": float(dia.sum(axis=1).max()), "dias": int(len(dia))}

quien = sys.argv[2:] or ["todas"]
todas = "todas" in quien
if todas or "arq" in quien: fig_arquitectura()
if todas or "dis" in quien: fig_diseno()
if todas or "eda" in quien:
    med = fig_vistas_creadora(); R["exploratorio"]["mediana_de_medianas"] = med; fig_multiplo(); fig_concentracion()
if todas or "com" in quien: fig_comentarios()
if todas or "imp" in quien: fig_importancia()
if todas or "cap" in quien: fig_captura()
if todas or "ade" in quien: fig_adelanto()
if todas or "tem" in quien: fig_temas()
if todas or "fun" in quien: fig_funcionamiento()
json.dump(R, open(os.path.join(OUT, "resultados.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
