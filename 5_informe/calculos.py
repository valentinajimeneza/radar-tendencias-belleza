# Cálculos para la v4 del informe (devolución del 24-nov). Se corre desde la raíz del proyecto con .venv.
# Solo lee archivos del proyecto; escribe en la carpeta de salida que se pasa como argumento.
import sys, os, json, types, pathlib, warnings
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
_m = types.ModuleType("nov_poblacion"); _m.RES = pathlib.Path("modelado/resultados_4nov"); sys.modules["nov_poblacion"] = _m
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, "modelado")
from preparar import senales
from nov_seleccion import Comite
import modelos as M

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
R = {}
pob = pd.read_pickle("modelado/datos_4nov/poblacion_24h.pkl")
apr = pob[pob.periodo != "fresco"].copy()
fre = pob[pob.periodo == "fresco"].copy()
v = pd.read_csv("app_tendencias/datos_app/videos.csv")
p = v[v.fuente == "prueba"].copy().set_index("video_id")
p = p.drop(columns=["vistas_24h"]).join(fre.set_index("video_id")[["vistas_24h", "ref_modelo", "canal"]].rename(columns={"canal": "canal_pob"}))
p["regla"] = p["vistas_24h"] / p["ref_modelo"]
print("prueba", len(p), "AP comite disparo", round(AP(p.se_disparo.eq("SI"), p.punt_disparo), 3))

def boot_ap(y, scores, canal, B=2000, seed=7, w=None):
    """AP de cada puntaje con IC90 por creadora y diferencias pareadas contra el primero."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); canal = np.asarray(canal)
    grupos = {c: np.where(canal == c)[0] for c in pd.unique(canal)}; cc = list(grupos)
    S = {k: np.asarray(s) for k, s in scores.items()}
    W = None if w is None else np.asarray(w)
    def ap(idx, s):
        return AP(y[idx], S[s][idx], sample_weight=None if W is None else W[idx])
    base = {k: ap(np.arange(len(y)), k) for k in S}
    res = {k: [] for k in S}
    for _ in range(B):
        idx = np.concatenate([grupos[c] for c in rng.choice(cc, len(cc))])
        if y[idx].sum() == 0:
            continue
        for k in S:
            res[k].append(ap(idx, k))
    res = {k: np.array(x) for k, x in res.items()}
    out = {}
    k0 = list(S)[0]
    for k in S:
        d = {"ap": round(base[k], 3), "lo": round(float(np.quantile(res[k], .05)), 3), "hi": round(float(np.quantile(res[k], .95)), 3)}
        if k != k0:
            dif = res[k0] - res[k]
            d.update({"dif_vs_" + k0: round(base[k0] - base[k], 3), "dif_lo": round(float(np.quantile(dif, .05)), 3),
                      "dif_hi": round(float(np.quantile(dif, .95)), 3), "pct_positiva": round(100 * float((dif > 0).mean()), 1)})
        out[k] = d
    return out

def lista(y, s, k=None):
    y = np.asarray(y); s = np.asarray(s); k = k or round(0.10 * len(y))
    o = np.argsort(-s)
    return {"k": int(k), "en_lista": int(y[o[:k]].sum()), "top10": int(y[o[:10]].sum()), "acierto": round(100 * y[o[:k]].mean(), 1)}

# ---------------- historial y logística: tendencia (etiqueta propuesta) ----------------
apr_t = apr[apr.etiqueta != "DUDA"]
hist_t = apr_t.groupby("canal_id")["etiqueta"].apply(lambda s: (s == "SI").mean())
t = p[p.tendencia != "DUDA"].copy()
t["y"] = t.tendencia.eq("SI")
t["historial"] = (t.canal_id.map(hist_t).fillna(0) + 0.01) * t["regla"]
# logística de 8 señales reentrenada como en la prueba
fre_i = fre.set_index("video_id")
Xa = senales(apr_t, "base"); ya = apr_t.etiqueta.eq("SI").values
lg = M.logistica().fit(Xa.values, ya)
t["logistica"] = lg.predict_proba(senales(fre_i.loc[t.index], "base").values)[:, 1]
y = t.y.values
R["tendencia_prueba"] = boot_ap(y, {"comite": t.punt_tendencia, "regla": t.regla, "logistica": t.logistica, "historial": t.historial}, t.canal_id)
R["tendencia_lista"] = {k: lista(y, t[c]) for k, c in [("comite", "punt_tendencia"), ("regla", "regla"), ("logistica", "logistica"), ("historial", "historial")]}
print("TENDENCIA", json.dumps(R["tendencia_prueba"], ensure_ascii=False)); print(R["tendencia_lista"])
# curva de captura
filas = []
n = len(t); pos = y.sum()
for k, c in [("Comité elegido", "punt_tendencia"), ("Logística de 8 señales", "logistica"), ("Regla de historial", "historial"), ("Regla simple", "regla")]:
    o = np.argsort(-t[c].values); cum = np.cumsum(y[o])
    for i in range(n):
        filas.append((k, (i + 1) / n, cum[i] / pos))
pd.DataFrame(filas, columns=["modelo", "revisado", "capturado"]).to_csv(os.path.join(OUT, "curva_captura.csv"), index=False)

# ---------------- historial: se disparó ----------------
hist_d = apr.groupby("canal_id")["despega"].mean()
d = p.copy(); d["y"] = d.se_disparo.eq("SI")
d["historial"] = (d.canal_id.map(hist_d).fillna(0) + 0.01) * d["regla"]
Xd = senales(apr, "base"); lgd = M.logistica().fit(Xd.values, apr.despega.astype(bool).values)
d["logistica"] = lgd.predict_proba(senales(fre_i.loc[d.index], "base").values)[:, 1]
R["disparo_prueba"] = boot_ap(d.y.values, {"comite": d.punt_disparo, "regla": d.regla, "logistica": d.logistica, "historial": d.historial}, d.canal_id)
R["disparo_lista"] = {k: lista(d.y.values, d[c]) for k, c in [("comite", "punt_disparo"), ("regla", "regla"), ("logistica", "logistica"), ("historial", "historial")]}
print("DISPARO", json.dumps(R["disparo_prueba"], ensure_ascii=False)); print(R["disparo_lista"])

# ---------------- tienda y cabello ----------------
tt = t[t.y]
por_canal = tt.groupby(["canal_id"]).size().sort_values(ascending=False)
top = por_canal.index[0]
R["tienda"] = {"tendencias": int(por_canal.iloc[0]), "nombre": str(tt.loc[tt.canal_id == top, "canal_pob"].iloc[0])}
cab = tt[tt.temas.fillna("").str.contains("abello", case=False)]
R["cabello"] = {"tendencias_cabello": int(len(cab)), "de_la_tienda": int((cab.canal_id == top).sum()),
                "temas_ejemplo": tt.temas.fillna("").value_counts().head(8).to_dict()}
cab_all = t[t.temas.fillna("").str.contains("abello", case=False)]
R["cabello"]["ap_cabello"] = round(AP(cab_all.y, cab_all.punt_tendencia), 3)
sin = cab_all[cab_all.canal_id != top]
R["cabello"]["ap_cabello_sin_tienda"] = round(AP(sin.y, sin.punt_tendencia), 3) if sin.y.sum() else None
R["cabello"]["tend_cabello_sin_tienda"] = int(sin.y.sum())
print("TIENDA/CABELLO", R["tienda"], R["cabello"])

# ---------------- validación manual: estratos, reentrenamiento e intervalos ----------------
HOJA = "Etiquetado_Valen/3_HOJA_DE_ETIQUETADO.xlsx"
hv = pd.read_excel(HOJA, sheet_name="Videos", dtype=str).fillna("")
for c in hv.columns: hv[c] = hv[c].str.strip()
hv["TENDENCIA"] = hv["TU DECISIÓN"].str.split(" · ").str[0].str.upper()
hv["SEGURA"] = hv["TU DECISIÓN"].str.contains("los comentarios lo piden", regex=False)
hv["hecho"] = hv.TENDENCIA.isin(["SI", "NO", "DUDA"])
hv = hv[hv.hecho]
revisados = pob[pob.fuente == "guia"].copy()
revisados["parte"] = np.where(revisados.periodo == "fresco", "Examen", "Aprendizaje")
estrato = (revisados.etiqueta + np.where(revisados.etiqueta == "NO", " " + revisados.confianza, "")).rename("estrato")
revisados["estrato"] = estrato
decision = json.load(open("modelado/resultados_4nov/decision_4nov.json", encoding="utf-8"))

def evaluar(etiq):
    vv = pob.copy()
    vv["etiqueta"] = vv.video_id.map(etiq).fillna(vv.etiqueta)
    vv["tendencia"] = vv.etiqueta == "SI"
    aprender = vv[(vv.periodo != "fresco") & (vv.etiqueta != "DUDA")]
    examen = vv[(vv.periodo == "fresco") & (vv.etiqueta != "DUDA")].copy()
    com = Comite([(f, a) for f, a, c in decision["spec"]], [c for f, a, c in decision["spec"]])
    com.fit({"contenido": senales(aprender, "contenido").values}, aprender.tendencia.values)
    examen["p_comite"] = com.predict_proba({"contenido": senales(examen, "contenido").values})[:, 1]
    examen["p_regla"] = examen.vistas_24h / examen.ref_modelo
    h = aprender.groupby("canal_id")["tendencia"].mean()
    examen["p_historial"] = (examen.canal_id.map(h).fillna(0) + 0.01) * examen.p_regla
    return examen, aprender

def por_diseno(etiq, nombre):
    ex, aprender = evaluar(etiq)
    ex = ex.join(revisados.set_index("video_id")["estrato"], on="video_id")
    ex["revisado"] = ex.video_id.isin(set(etiq.index)); ex["guia"] = ex.estrato.notna()
    exam_rev = revisados[revisados.parte == "Examen"]
    N = exam_rev.estrato.value_counts()
    vv = etiq.rename("valen").to_frame().join(revisados.set_index("video_id")["estrato"])
    vv = vv[vv.index.isin(exam_rev.video_id)]
    nrev = vv.estrato.value_counts()
    nsi = vv.groupby("estrato")["valen"].apply(lambda s: int((s == "SI").sum()))
    ndu = vv.groupby("estrato")["valen"].apply(lambda s: int((s == "DUDA").sum()))
    tasa = vv[vv.valen != "DUDA"].groupby("estrato")["valen"].apply(lambda s: (s == "SI").mean())
    ex["y_esp"] = np.where(~ex.guia, 0.0, np.where(ex.revisado, ex.tendencia.astype(float), ex.estrato.map(tasa)))
    ex["peso"] = np.where(~ex.guia, 1.0, np.where(ex.revisado, ex.estrato.map(N / nrev), 0.0))
    k = round(0.10 * len(ex))
    estr = pd.DataFrame({"N": N, "revisados": nrev, "SI": nsi, "DUDA": ndu, "tasa_SI": tasa.round(3), "peso": (N / nrev).round(2)})
    estr["tendencias_estimadas"] = (estr.tasa_SI * estr.N).round(1)
    out = {"examen_n": int(len(ex)), "lista_k": int(k), "aprender_n": int(len(aprender)), "aprender_pos": int(aprender.tendencia.sum()),
           "tendencias_estimadas": round(float(ex.y_esp.sum()), 1), "estratos": estr.reset_index().to_dict(orient="records"),
           "no_guia_n": int((~ex.guia).sum())}
    for col, et in (("p_comite", "comite"), ("p_historial", "historial"), ("p_regla", "regla")):
        o = ex.sort_values(col, ascending=False)
        tp = o.y_esp.head(k).sum(); tot = ex.y_esp.sum(); P_, R_ = tp / k, tp / tot
        out[et] = {"tp": round(float(tp), 1), "precision": round(100 * P_, 1), "recall": round(100 * R_, 1), "f1": round(2 * P_ * R_ / (P_ + R_), 2)}
    m = ex.peso > 0
    out["ap"] = boot_ap(ex.loc[m, "tendencia"].values, {"comite": ex.loc[m, "p_comite"], "historial": ex.loc[m, "p_historial"], "regla": ex.loc[m, "p_regla"]},
                        ex.loc[m, "canal_id"], w=ex.loc[m, "peso"].values)
    print("POR DISEÑO", nombre, json.dumps({k_: out[k_] for k_ in out if k_ != "estratos"}, ensure_ascii=False)); print(estr)
    return out

amplia = hv.set_index("video_id")["TENDENCIA"]
h2 = hv.copy(); h2.loc[(h2.TENDENCIA == "SI") & ~h2.SEGURA, "TENDENCIA"] = "NO"
estricta = h2.set_index("video_id")["TENDENCIA"]
R["revision_amplia"] = por_diseno(amplia, "AMPLIA")
R["revision_estricta"] = por_diseno(estricta, "ESTRICTA")
# composición de la revisión
b1 = hv[hv.BLOQUE.str.startswith("1")]; b2 = hv[~hv.BLOQUE.str.startswith("1")]
R["revision_conteos"] = {"bloque1": b1.TENDENCIA.value_counts().to_dict(), "bloque2": b2.TENDENCIA.value_counts().to_dict(),
                         "bloque1_n": int(len(b1)), "bloque2_n": int(len(b2))}
print(R["revision_conteos"])

# ---------------- comentarios a las 24 horas ----------------
c24 = pob.coment_24h.fillna(0)
cats = pd.cut(c24, [-0.5, 0.5, 4.5, 19.5, np.inf], labels=["0", "1 a 4", "5 a 19", "20 o más"])
R["comentarios_24h"] = {"pct": (100 * cats.value_counts(normalize=True)).round(1).reindex(["0", "1 a 4", "5 a 19", "20 o más"]).to_dict(),
                        "mediana": float(c24.median()),
                        "por_mil_vistas_mediana": round(float((1000 * c24 / pob.vistas_24h).median()), 2),
                        "por_mil_vistas_mediana_con_coment": round(float((1000 * c24 / pob.vistas_24h)[c24 > 0].median()), 2),
                        "pct_cero_tendencias": round(100 * float((c24[pob.etiqueta == "SI"] == 0).mean()), 1),
                        "pct_cero_disparo": round(100 * float((c24[pob.despega.astype(bool)] == 0).mean()), 1)}
print("COMENTARIOS", R["comentarios_24h"])
pob[["video_id", "vistas_24h", "coment_24h", "etiqueta", "despega"]].to_csv(os.path.join(OUT, "coment_vistas.csv"), index=False)

# ---------------- exploratorio ----------------
cre = pob.groupby("canal_id").agg(videos=("video_id", "size"), v14_mediana=("vistas_336h", "median"), normal=("ref_modelo", "median"),
                                  tendencias=("etiqueta", lambda s: int((s == "SI").sum())), disparos=("despega", "sum"))
cre.to_csv(os.path.join(OUT, "creadoras.csv"))
pob[["video_id", "canal_id", "multiplo", "vistas_336h", "vistas_24h", "ref_modelo", "despega", "etiqueta", "periodo"]].to_csv(os.path.join(OUT, "videos_pob.csv"), index=False)
cs = cre.videos.sort_values(ascending=False).cumsum() / cre.videos.sum()
R["exploratorio"] = {"creadoras": int(len(cre)), "videos": int(len(pob)),
                     "v14_mediana_creadora_min": float(cre.v14_mediana.min()), "v14_mediana_creadora_max": float(cre.v14_mediana.max()),
                     "pct_videos_top10pct_creadoras": round(100 * float(cs.iloc[int(round(0.1 * len(cre))) - 1]), 1),
                     "pct_videos_top20_creadoras": round(100 * float(cs.iloc[19]), 1),
                     "creadoras_1_video": int((cre.videos == 1).sum()), "videos_max": int(cre.videos.max()),
                     "mult_ge3": round(100 * float((pob.multiplo >= 3).mean()), 1), "mult_ge5": round(100 * float((pob.multiplo >= 5).mean()), 1),
                     "mult_mediana": round(float(pob.multiplo.median()), 2),
                     "pct_tend_top_creadoras": None}
tc = cre.tendencias.sort_values(ascending=False)
R["exploratorio"]["tend_top5_creadoras"] = int(tc.head(5).sum()); R["exploratorio"]["tend_total"] = int(tc.sum())
R["exploratorio"]["creadoras_con_tend"] = int((tc > 0).sum())
print("EXPLORATORIO", R["exploratorio"])

# ---------------- alcance acumulado de una tendencia típica ----------------
horas = [6, 12, 24, 48, 72, 168, 336]
for nombre, sub in (("tend_prueba", fre[fre.etiqueta == "SI"]), ("tend_todas", pob[pob.etiqueta == "SI"]), ("disp_todas", pob[pob.despega.astype(bool)])):
    fr = pd.DataFrame({h: sub["vistas_%dh" % h] / sub["vistas_336h"] for h in horas})
    R["alcance_" + nombre] = {"n": int(len(sub)), "mediana": fr.median().round(3).to_dict(), "q25": fr.quantile(.25).round(3).to_dict(), "q75": fr.quantile(.75).round(3).to_dict(),
                              "n_validos": fr.notna().sum().to_dict()}
    print("ALCANCE", nombre, R["alcance_" + nombre]["mediana"], R["alcance_" + nombre]["n_validos"])

json.dump(R, open(os.path.join(OUT, "resultados.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("listo")
