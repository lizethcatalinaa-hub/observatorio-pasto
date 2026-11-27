# =====================================================================
# OBSERVATORIO: DESOCUPACIÓN Y DELITO EN PASTO, 2019-2025
# Autoras: Lizeth Catalina Agreda Villota y Claudia Andrea Moncayo Puerres
# Seminario de Investigación Regional II · Universidad de Nariño
#
# VERSIÓN LIVIANA PARA RENDER (enlace permanente): la IA usa Gemini para los embeddings y las respuestas,
# sin PyTorch, para caber en 512 MB de memoria. También funciona en Colab.
# Los datos y los documentos de la IA se descargan de una carpeta PÚBLICA de Drive,
# por eso no pide permisos ni hay que subir archivos a mano.
# =====================================================================
import os
import sys
import glob
import warnings

warnings.filterwarnings("ignore")

# ------------------------- CONFIGURACIÓN -------------------------
# Carpeta de Drive TRABAJO-FINAL-SEMINARIO, compartida como "Cualquier persona con el enlace".
# Debe contener BASE_FINAL_MODELOS.xlsx y los documentos para la IA (PDF, .ipynb, .docx).
ID_CARPETA_DRIVE = "1LKRFYAViNCk7lNWu4DYlif4ZXEL4l7Is"
CARPETA_DATOS = "datos_drive"          # aquí se descarga la carpeta de Drive
CARPETA_LOCAL = "documentos"           # alternativa: documentos subidos directo al Space
ACTIVAR_IA = True
# Clave gratuita de Gemini (Google AI Studio). En Colab: ícono de llave 🔑 -> secreto "GEMINI_API_KEY".
# En Hugging Face: Settings -> Variables and secrets -> New secret "GEMINI_API_KEY".
# En Render: Environment -> Add Environment Variable "GEMINI_API_KEY".
def leer_clave_gemini():
    clave = os.environ.get("GEMINI_API_KEY", "")
    if not clave:
        try:
            from google.colab import userdata
            clave = userdata.get("GEMINI_API_KEY") or ""
        except Exception:
            clave = ""
    return clave.strip()

TITULO = "Desocupación y delito en Pasto, 2019–2025"
SUBTITULO = ("Relación entre la tasa de desocupación y los delitos patrimoniales "
             "y violentos en la zona urbana de Pasto")
AUTORAS = ["Lizeth Catalina Agreda Villota", "Claudia Andrea Moncayo Puerres"]
CURSO = "Seminario de Investigación Regional II · Programa de Economía · Universidad de Nariño"
ENLACES = {
    "DANE – Gran Encuesta Integrada de Hogares (mercado laboral)":
        "https://www.dane.gov.co/index.php/estadisticas-por-tema/mercado-laboral/empleo-y-desempleo",
    "DANE – Índice de Precios al Consumidor (IPC)":
        "https://www.dane.gov.co/index.php/estadisticas-por-tema/precios-y-inflacion/indice-de-precios-al-consumidor-ipc",
    "Policía Nacional – Estadística delictiva (SIEDCO)":
        "https://www.policia.gov.co/estadistica-delictiva",
    "Carpeta de datos y documentos del proyecto (Google Drive)":
        f"https://drive.google.com/drive/folders/{ID_CARPETA_DRIVE}",
}
EN_COLAB = "google.colab" in sys.modules


# ------------------------- DESCARGA DESDE DRIVE (sin permisos) -------------------------
def descargar_carpeta_drive(forzar=False):
    """Descarga la carpeta pública de Drive. Devuelve la lista de archivos descargados."""
    import gdown
    if forzar or not glob.glob(os.path.join(CARPETA_DATOS, "**", "*.*"), recursive=True):
        print("Descargando la carpeta pública de Drive...")
        try:
            gdown.download_folder(id=ID_CARPETA_DRIVE, output=CARPETA_DATOS, quiet=True,
                                  use_cookies=False, remaining_ok=True)
        except Exception as e:
            print(f"⚠ No se pudo descargar la carpeta de Drive: {e}\n"
                  "  Revisen que esté compartida como 'Cualquier persona con el enlace'.")
    return [f for f in glob.glob(os.path.join(CARPETA_DATOS, "**", "*"), recursive=True) if os.path.isfile(f)]


def buscar_base():
    """Busca BASE_FINAL_MODELOS*.xlsx en la carpeta actual, en 'documentos' o en la descarga de Drive."""
    for patron in ["BASE_FINAL_MODELOS*.xlsx", os.path.join(CARPETA_LOCAL, "**", "BASE_FINAL_MODELOS*.xlsx"),
                   os.path.join(CARPETA_DATOS, "**", "BASE_FINAL_MODELOS*.xlsx")]:
        encontrados = sorted(glob.glob(patron, recursive=True))
        if encontrados:
            return encontrados[0]
    descargar_carpeta_drive()
    encontrados = sorted(glob.glob(os.path.join(CARPETA_DATOS, "**", "BASE_FINAL_MODELOS*.xlsx"), recursive=True))
    if not encontrados:
        raise FileNotFoundError(
            "No encontré BASE_FINAL_MODELOS.xlsx. Pónganlo dentro de la carpeta de Drive "
            "TRABAJO-FINAL-SEMINARIO y compártanla como 'Cualquier persona con el enlace'.")
    return encontrados[0]


# =====================================================================
# DATOS Y MODELOS
# Carga la base final y estima los mismos modelos del artículo:
#   Objetivo 2: MCO (Newey-West) y Binomial Negativa
#   Objetivo 3: ARDL, VAR, causalidad de Granger (Newey-West) e impulso-respuesta
# Las especificaciones son las del notebook de la investigación.
# =====================================================================
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.tsa.stattools import acf
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. Carga de la base
# ---------------------------------------------------------------------
ARCHIVO_BASE = buscar_base()
print(f"Base: {ARCHIVO_BASE}")
DF = pd.read_excel(ARCHIVO_BASE, sheet_name="Datos")
COLUMNAS_ORIGINALES = list(DF.columns)
DF["fecha"] = pd.PeriodIndex(DF["fecha"].astype(str), freq="M")
DF = DF.set_index("fecha").sort_index()

# Verificaciones (las mismas del notebook de la investigación)
assert len(DF) == 84, f"Se esperaban 84 meses, se encontraron {len(DF)}."
assert DF.index[0] == pd.Period("2019-01", "M") and DF.index[-1] == pd.Period("2025-12", "M")
assert int(DF["d_pandemia"].sum()) == 6, "d_pandemia debe sumar 6 (mar-ago 2020)."

# Variables que el notebook crea dentro de cada sección
DF["d_quiebre_2020"] = (DF.index >= pd.Period("2020-03", "M")).astype(int)
DF["d_pandemia_larga"] = ((DF.index >= pd.Period("2020-03", "M")) &
                          (DF.index <= pd.Period("2021-12", "M"))).astype(int)
for v in ["ln_patrimoniales", "ln_violentos", "td_pen"]:
    DF[f"{v}_l1"] = DF[v].shift(1)
    DF[f"{v}_l2"] = DF[v].shift(2)
DF["anio"] = DF.index.year
DF["d_paro_2021"] = ((DF.index >= pd.Period("2021-04", "M")) & (DF.index <= pd.Period("2021-06", "M"))).astype(int)
for _d in ["patrimoniales", "violentos"]:      # delitos en trimestre móvil (mes central), como la GEIH
    DF[f"{_d}_tm"] = DF[_d].rolling(3, center=True).sum()
    DF[f"ln_{_d}_tm"] = np.log(DF[f"{_d}_tm"])
MASCARAS = {
    "sin_imput": ~((DF.index >= pd.Period("2020-01", "M")) & (DF.index <= pd.Period("2020-09", "M"))),
    "sin_pandemia": ~((DF.index >= pd.Period("2020-03", "M")) & (DF.index <= pd.Period("2021-12", "M"))),
}
print(f"✅ Base cargada: {len(DF)} meses ({DF.index[0]} a {DF.index[-1]})")

# ---------------------------------------------------------------------
# 2. Nombres legibles
# ---------------------------------------------------------------------
NOMBRES = {
    "td_pen": "Tasa de desocupación (%)",
    "tso_pen": "Tasa de subocupación (%)",
    "salario_real": "Salario mínimo real (pesos de dic-2018)",
    "hurto_personas": "Hurto a personas",
    "hurto_motos": "Hurto a motocicletas",
    "lesiones": "Lesiones personales",
    "homicidios": "Homicidios",
    "patrimoniales": "Delitos patrimoniales",
    "violentos": "Delitos violentos",
}
TASAS = ["td_pen", "tso_pen", "salario_real"]          # se promedian al agregar
CONTEOS = ["hurto_personas", "hurto_motos", "lesiones", "homicidios",
           "patrimoniales", "violentos"]                 # se suman al agregar
DELITOS = {"patrimoniales": "Delitos patrimoniales", "violentos": "Delitos violentos"}
NOMBRES_REG = {
    "td_pen": "Tasa de desocupación", "td_central": "Tasa de desocupación (trim. móvil)",
    "tso_pen": "Tasa de subocupación", "tso_central": "Tasa de subocupación (trim. móvil)",
    "ln_salario_real": "Salario real (log)", "d_pandemia": "Cuarentena estricta (mar-ago 2020)",
    "d_pandemia_larga": "Pandemia (mar-2020 a dic-2021)", "d_quiebre_2020": "Quiebre desde mar-2020",
    "d_sep2022": "Cambio de nivel desde sep-2022", "t": "Tendencia", "const": "Constante",
    "alpha": "α (sobredispersión)", "ln_patrimoniales_l1": "Delitos del mes anterior (persistencia)",
    "ln_violentos_l1": "Delitos del mes anterior (persistencia)",
    "td_pen_l1": "Desocupación hace 1 mes", "td_pen_l2": "Desocupación hace 2 meses",
}

# ---------------------------------------------------------------------
# 3. Especificaciones (iguales al artículo)
# ---------------------------------------------------------------------
DUMMIES_MES = [f"mes_{m:02d}" for m in range(2, 13)]
BASE_X = {"patrimoniales": ["td_pen", "tso_pen", "ln_salario_real", "d_pandemia", "t"] + DUMMIES_MES}
BASE_X["violentos"] = BASE_X["patrimoniales"] + ["d_quiebre_2020"]


def especificaciones(delito):
    """Modelo principal y pruebas de robustez de la Tabla 3 del artículo.
    nombre -> (variables, rezagos NW, muestra, sufijo de la variable dependiente)"""
    base = BASE_X[delito]
    sin = lambda *vs: [v for v in base if v not in vs]
    specs = {
        "Modelo principal": (base, 3, None, ""),
        "Trimestre móvil (delitos y desocupación)":
            ([{"td_pen": "td_central", "tso_pen": "tso_central"}.get(v, v) for v in base], 3, None, "_tm"),
        "Sin subocupación": (sin("tso_pen"), 3, None, ""),
        "Sin enero-septiembre de 2020 (subocupación imputada)": (sin("d_pandemia"), 3, "sin_imput", ""),
        "Sin pandemia (excluye marzo 2020 a diciembre 2021)": (sin("d_pandemia"), 3, "sin_pandemia", ""),
        "Pandemia extendida como dummy (mar-2020 a dic-2021)":
            (["d_pandemia_larga" if v == "d_pandemia" else v for v in base], 3, None, ""),
        "Con dummy de paro nacional 2021": (base + ["d_paro_2021"], 3, None, ""),
        "Sin salario real": (sin("ln_salario_real"), 3, None, ""),
        "Sin tendencia": (sin("t"), 3, None, ""),
        "Errores Newey-West con 6 rezagos": (base, 6, None, ""),
    }
    if delito == "patrimoniales":
        specs["Con dummy desde septiembre de 2022"] = (base + ["d_sep2022"], 3, None, "")
    else:
        specs["Sin escalón de 2020"] = (sin("d_quiebre_2020"), 3, None, "")
    return specs


def datos_modelo(delito, vars_x, muestra=None, sufijo=""):
    d = DF if muestra is None else DF[MASCARAS[muestra]]
    return d.dropna(subset=list(vars_x) + [delito + sufijo, "ln_" + delito + sufijo])


def var_td(vars_x):
    return "td_central" if "td_central" in vars_x else "td_pen"


def efecto_pct(b):
    """Cambio % en los delitos por 1 punto porcentual más de desocupación (modelos en log o conteo)."""
    return (np.exp(b) - 1) * 100


def estrellas(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# ---------------------------------------------------------------------
# 4. Funciones de estimación
# ---------------------------------------------------------------------
_CACHE = {}


def estimar_mco(delito, vars_x, maxlags=3, muestra=None, sufijo=""):
    clave = ("MCO", delito, tuple(vars_x), maxlags, muestra, sufijo)
    if clave not in _CACHE:
        d = datos_modelo(delito, vars_x, muestra, sufijo)
        X = sm.add_constant(d[vars_x])
        _CACHE[clave] = sm.OLS(d["ln_" + delito + sufijo], X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return _CACHE[clave]


def estimar_nb(delito, vars_x, maxlags=3, muestra=None, sufijo=""):
    clave = ("NB", delito, tuple(vars_x), maxlags, muestra, sufijo)
    if clave in _CACHE:
        return _CACHE[clave]
    d = datos_modelo(delito, vars_x, muestra, sufijo)
    y = d[delito + sufijo]
    X = sm.add_constant(d[vars_x])
    # Poisson como punto de partida y α inicial de Cameron-Trivedi
    pois = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    mu = np.asarray(pois.fittedvalues)
    dep = ((y.values - mu) ** 2 - y.values) / mu
    alpha_ini = max(float(np.asarray(sm.OLS(dep, mu).fit().params)[0]), 1e-3)
    inicio = np.append(pois.params.values, alpha_ini)
    for metodo in ["newton", "bfgs", "nm"]:
        try:
            tmp = NegativeBinomial(y, X, loglike_method="nb2").fit(
                method=metodo, maxiter=5000, disp=False, start_params=inicio)
            res = NegativeBinomial(y, X, loglike_method="nb2").fit(
                method=metodo, maxiter=5000, disp=False, start_params=tmp.params.values,
                cov_type="HAC", cov_kwds={"maxlags": maxlags})
            if np.all(np.isfinite(res.bse)) and res.params["alpha"] > 0:
                _CACHE[clave] = res
                return res
        except Exception:
            continue
    raise RuntimeError(f"La Binomial Negativa no convergió para {delito}.")


def estimar(modelo, delito, especificacion):
    vars_x, maxlags, muestra, sufijo = especificaciones(delito)[especificacion]
    if modelo == "MCO":
        return estimar_mco(delito, vars_x, maxlags, muestra, sufijo), vars_x
    return estimar_nb(delito, vars_x, maxlags, muestra, sufijo), vars_x


# ARDL (objetivo 3): ARDL(1,2) patrimoniales y ARDL(1,0) violentos
ARDL_X = {
    "patrimoniales": ["ln_patrimoniales_l1", "td_pen", "td_pen_l1", "td_pen_l2", "tso_pen",
                      "ln_salario_real", "d_pandemia", "t"] + DUMMIES_MES,
    "violentos": ["ln_violentos_l1", "td_pen", "tso_pen", "ln_salario_real",
                  "d_pandemia", "d_quiebre_2020", "t"] + DUMMIES_MES,
}
ARDL_TD = {"patrimoniales": ["td_pen", "td_pen_l1", "td_pen_l2"], "violentos": ["td_pen"]}


def estimar_ardl(delito, maxlags=3):
    d = DF.dropna(subset=ARDL_X[delito])
    X = sm.add_constant(d[ARDL_X[delito]])
    res = sm.OLS(d["ln_" + delito], X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    ols = sm.OLS(d["ln_" + delito], X).fit()      # sin HAC, para Breusch-Godfrey
    return res, ols


def efectos_ardl(modelo, vars_td):
    """Persistencia (ρ), efecto de corto plazo (suma de β) y de largo plazo (Σβ / (1-ρ)), con método delta."""
    nombres = list(modelo.params.index)
    rho_var = [v for v in nombres if v.startswith("ln_") and v.endswith("_l1")][0]
    rho = modelo.params[rho_var]
    suma = sum(modelo.params[v] for v in vars_td)
    R = np.zeros(len(nombres))
    for v in vars_td:
        R[nombres.index(v)] = 1
    t_suma = modelo.t_test(R)
    se_suma = float(np.asarray(t_suma.sd).item())
    p_suma = float(np.asarray(t_suma.pvalue).item())
    LP = suma / (1 - rho)
    grad = np.zeros(len(nombres))
    for v in vars_td:
        grad[nombres.index(v)] = 1 / (1 - rho)
    grad[nombres.index(rho_var)] = suma / (1 - rho) ** 2
    se_LP = float(np.sqrt(grad @ modelo.cov_params().values @ grad))
    p_LP = float(2 * (1 - stats.norm.cdf(abs(LP / se_LP))))
    return {"rho": rho, "se_rho": modelo.bse[rho_var], "p_rho": modelo.pvalues[rho_var],
            "suma": suma, "se_suma": se_suma, "p_suma": p_suma,
            "LP": LP, "se_LP": se_LP, "p_LP": p_LP}


# VAR (objetivo 3): 6 rezagos patrimoniales, 3 violentos (BIC), constante y tendencia
EXOG_VAR = {"patrimoniales": DUMMIES_MES + ["d_pandemia"],
            "violentos": DUMMIES_MES + ["d_pandemia", "d_quiebre_2020"]}
REZAGOS_VAR = {"patrimoniales": 6, "violentos": 3}


def estimar_var(delito):
    datos = DF[["td_pen", "ln_" + delito]].copy()
    exog = DF[EXOG_VAR[delito]].copy()
    return VAR(datos, exog=exog).fit(REZAGOS_VAR[delito], trend="ct")


def reconstruir_regresion(modelo, var_objetivo, maxlags_nw=3):
    """Reconstruye una ecuación del VAR como MCO con errores Newey-West (igual que el notebook)."""
    y_full = np.asarray(modelo.model.endog)
    exog_full = modelo.model.exog
    k_ar = modelo.k_ar
    names = list(modelo.names)
    n_total = y_full.shape[0]
    n_eff = n_total - k_ar
    y = y_full[k_ar:, names.index(var_objetivo)]
    columnas, col_names = [np.ones(n_eff), np.arange(k_ar + 1, n_total + 1).astype(float)], ["const", "trend"]
    for lag in range(1, k_ar + 1):
        for j, name in enumerate(names):
            columnas.append(y_full[k_ar - lag:n_total - lag, j])
            col_names.append(f"L{lag}.{name}")
    if exog_full is not None and np.asarray(exog_full).shape[1] > 0:
        exog_eff = np.asarray(exog_full)[k_ar:, :]
        for j in range(exog_eff.shape[1]):
            columnas.append(exog_eff[:, j])
            col_names.append(f"exog_{j}")
    X_df = pd.DataFrame(np.column_stack(columnas), columns=col_names)
    return sm.OLS(y, X_df).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags_nw}), k_ar


def wald_granger(reg, k_ar, var_causante):
    restricciones = [f"L{lag}.{var_causante} = 0" for lag in range(1, k_ar + 1)
                     if f"L{lag}.{var_causante}" in reg.params.index]
    w = reg.wald_test(", ".join(restricciones), scalar=True, use_f=True)
    return float(w.statistic), int(w.df_num), float(w.pvalue)


def escalar_irf(modelo, periodos=12, seed=123):
    """IRF ortogonalizada: respuesta del delito (%) a +1 p.p. de desocupación,
    y respuesta de la desocupación (p.p.) a +10 % en el delito. Intervalos Monte Carlo 95 %."""
    irf = modelo.irf(periodos)
    lower, upper = irf.errband_mc(orth=True, repl=1000, signif=0.05, seed=seed)
    orth = irf.orth_irfs
    f_td, f_del, esc10 = orth[0, 0, 0], orth[0, 1, 1], np.log(1.10)
    a_pct = lambda x: (np.exp(x) - 1) * 100
    return {
        "del_a_td": (a_pct(orth[:, 1, 0] / f_td), a_pct(lower[:, 1, 0] / f_td), a_pct(upper[:, 1, 0] / f_td)),
        "td_a_del": (orth[:, 0, 1] / f_del * esc10, lower[:, 0, 1] / f_del * esc10, upper[:, 0, 1] / f_del * esc10),
    }


# ---------------------------------------------------------------------
# 5. Estimación de los modelos principales (una sola vez al cargar)
# ---------------------------------------------------------------------
print("Estimando modelos (puede tardar 1-2 minutos)...")
MCO, NB, ARDL, ARDL_OLS, EF_ARDL, VARS, IRF, GRANGER = {}, {}, {}, {}, {}, {}, {}, []
for d in DELITOS:
    MCO[d], _ = estimar("MCO", d, "Modelo principal")
    NB[d], _ = estimar("Binomial Negativa", d, "Modelo principal")
    ARDL[d], ARDL_OLS[d] = estimar_ardl(d)
    EF_ARDL[d] = efectos_ardl(ARDL[d], ARDL_TD[d])
    VARS[d] = estimar_var(d)
    for nw in [3, 6]:
        reg_del, k = reconstruir_regresion(VARS[d], "ln_" + d, nw)
        reg_td, _ = reconstruir_regresion(VARS[d], "td_pen", nw)
        for direccion, reg, causa in [(f"Desocupación → {DELITOS[d].lower()}", reg_del, "td_pen"),
                                      (f"{DELITOS[d]} → desocupación", reg_td, "ln_" + d)]:
            F, gl, p = wald_granger(reg, k, causa)
            GRANGER.append({"Delito": DELITOS[d], "Dirección": direccion, "Rezagos NW": nw,
                            "Rezagos VAR": k, "F": round(F, 3), "gl": gl, "p-valor": round(p, 4),
                            "Conclusión": "Ayuda a predecir" if p < 0.05 else
                                          ("Evidencia débil (p<0,10)" if p < 0.10 else "No ayuda a predecir")})
    print(f"  ✓ {DELITOS[d]}")
GRANGER = pd.DataFrame(GRANGER)

# ---------------------------------------------------------------------
# 6. Indicadores clave para la portada
# ---------------------------------------------------------------------
ANUAL = DF.groupby("anio")[CONTEOS].sum()
KPI = {
    "td_max": DF["td_pen"].max(),
    "td_max_mes": DF["td_pen"].idxmax().strftime("%m/%Y"),
    "td_ultima": DF["td_pen"].iloc[-1],
    "var_pat": (ANUAL.loc[2025, "patrimoniales"] / ANUAL.loc[2019, "patrimoniales"] - 1) * 100,
    "var_vio": (ANUAL.loc[2025, "violentos"] / ANUAL.loc[2019, "violentos"] - 1) * 100,
    "nb_pat": efecto_pct(NB["patrimoniales"].params["td_pen"]),
    "nb_vio": efecto_pct(NB["violentos"].params["td_pen"]),
}
print("✅ Modelos listos")
for d in DELITOS:
    print(f"  {DELITOS[d]}: MCO {efecto_pct(MCO[d].params['td_pen']):+.2f} % (p={MCO[d].pvalues['td_pen']:.3f}) | "
          f"NB {efecto_pct(NB[d].params['td_pen']):+.2f} % (p={NB[d].pvalues['td_pen']:.3f}) | "
          f"ARDL largo plazo {efecto_pct(EF_ARDL[d]['LP']):+.2f} % (p={EF_ARDL[d]['p_LP']:.3f})")



# =====================================================================
# ASISTENTE IA (RAG) — lee los documentos descargados de la carpeta pública de Drive
# (o de la carpeta "documentos" si se suben directo al Space). No pide permisos.
# Se prepara en segundo plano: el observatorio abre de una vez y la IA se activa
# cuando termina de cargar (1-5 minutos).
# =====================================================================
import re, gc, json, time, threading
from pathlib import Path
from collections import defaultdict

TEXT_EXTENSIONS = {".py", ".txt", ".md"}
TIPOS = {".pdf": "pdf", ".docx": "docx", ".ipynb": "ipynb"}


class RAGSystem:
    def __init__(self):
        self.embedder = self.tokenizer = self.model = self.index = self.bm25 = None
        self.documents = []
        self.listo = False
        self.estado = "La IA se está preparando (1-5 minutos)..." if ACTIVAR_IA else "IA desactivada."
        self.lock = threading.RLock()
        self.model_lock = threading.RLock()
        self.last_sync = None
        self.stats = {"pdf_files": 0, "text_files": 0, "chunks": 0, "pages": 0, "archivos": []}


RAG = RAGSystem()
USAR_GEMINI, GEMINI_CLIENT, GEMINI_MODELOS, LLM_MODEL, EMB_MODELO = False, None, [], "(cargando)", None


def listar_documentos():
    raices = [CARPETA_LOCAL, CARPETA_DATOS]
    archivos = []
    for raiz in raices:
        for ruta in Path(raiz).rglob("*") if Path(raiz).exists() else []:
            ext = ruta.suffix.lower()
            tipo = TIPOS.get(ext, "texto" if ext in TEXT_EXTENSIONS else None)
            if ruta.is_file() and tipo:
                archivos.append({"ruta": ruta, "name": ruta.name, "tipo": tipo})
    vistos, unicos = set(), []
    for a in archivos:                      # evita duplicados con el mismo nombre
        if a["name"] not in vistos:
            vistos.add(a["name"])
            unicos.append(a)
    return unicos


def extraer_pdf(contenido):
    import fitz
    textos, n = [], 0
    with fitz.open(stream=contenido, filetype="pdf") as documento:
        for pagina in documento:
            n += 1
            t = pagina.get_text("text").strip()
            if t:
                textos.append({"page": n, "text": t})
    return textos, n


def extraer_docx(contenido):
    import docx
    from io import BytesIO
    d = docx.Document(BytesIO(contenido))
    bloques = [p.text for p in d.paragraphs if p.text.strip()]
    for tabla in d.tables:
        for fila in tabla.rows:
            bloques.append(" | ".join(c.text.strip() for c in fila.cells))
    secciones = [{"page": i // 25 + 1, "text": "\n".join(bloques[i:i + 25])} for i in range(0, len(bloques), 25)]
    return secciones, len(secciones)


def extraer_ipynb(contenido, nombre):
    nb = json.loads(contenido.decode("utf-8", errors="ignore"))
    secciones = []
    for i, celda in enumerate(nb.get("cells", []), 1):
        texto = "".join(celda.get("source", []))
        if celda.get("cell_type") == "code":
            salidas = []
            for out in celda.get("outputs", []):
                if out.get("output_type") == "stream":
                    salidas.append("".join(out.get("text", [])))
                elif "data" in out and "text/plain" in out["data"]:
                    salidas.append("".join(out["data"]["text/plain"]))
            salida = "\n".join(salidas)[:6000]
            texto = f"CÓDIGO DE LA INVESTIGACIÓN ({nombre}, celda {i}):\n{texto}"
            if salida.strip():
                texto += f"\n\nRESULTADO DE LA CELDA {i}:\n{salida}"
        if texto.strip():
            secciones.append({"page": i, "text": texto})
    return secciones, len(secciones)


def extraer(archivo):
    contenido = archivo["ruta"].read_bytes()
    if archivo["tipo"] == "pdf":
        return extraer_pdf(contenido)
    if archivo["tipo"] == "docx":
        return extraer_docx(contenido)
    if archivo["tipo"] == "ipynb":
        return extraer_ipynb(contenido, archivo["name"])
    texto = contenido.decode("utf-8", errors="ignore").strip()
    return ([{"page": 1, "text": texto}], 1) if texto else ([], 0)


def fragmentar_texto(texto, tam=160, traslape=30):
    palabras = re.sub(r"[ \t]+", " ", texto.replace("\x00", " ")).split()
    fragmentos = []
    for inicio in range(0, len(palabras), tam - traslape):
        frag = " ".join(palabras[inicio:inicio + tam]).strip()
        if len(frag) >= 50:
            fragmentos.append(frag)
        if inicio + tam >= len(palabras):
            break
    return fragmentos


def elegir_modelos_gemini(client):
    """Lista los modelos Gemini Flash disponibles para esta clave (del más nuevo al más viejo)."""
    candidatos = []
    for m in client.models.list():
        nombre = m.name.replace("models/", "")
        acciones = getattr(m, "supported_actions", None) or []
        if "generateContent" not in acciones or "flash" not in nombre:
            continue
        if any(x in nombre for x in ["image", "tts", "live", "audio", "embedding", "exp"]):
            continue
        candidatos.append(nombre)

    def clave(n):
        nums = re.findall(r"\d+(?:\.\d+)?", n)
        return ("preview" not in n, "lite" not in n, float(nums[0]) if nums else 0.0)

    return sorted(candidatos, key=clave, reverse=True)


def elegir_modelo_embeddings(client):
    candidatos = []
    for m in client.models.list():
        nombre = m.name.replace("models/", "")
        acciones = getattr(m, "supported_actions", None) or []
        if "embedContent" in acciones and "embedding" in nombre:
            candidatos.append(nombre)
    preferidos = [n for n in candidatos if "gemini" in n] + [n for n in candidatos if "gemini" not in n]
    return preferidos


def cargar_modelos_ia():
    global LLM_MODEL, USAR_GEMINI, GEMINI_CLIENT, GEMINI_MODELOS, EMB_MODELO
    clave = leer_clave_gemini()
    if not clave:
        raise RuntimeError("falta la clave GEMINI_API_KEY (en Render: Environment -> Add Environment Variable).")
    from google import genai
    GEMINI_CLIENT = genai.Client(api_key=clave)
    GEMINI_MODELOS = elegir_modelos_gemini(GEMINI_CLIENT)
    embs = elegir_modelo_embeddings(GEMINI_CLIENT)
    if not GEMINI_MODELOS or not embs:
        raise RuntimeError("la clave de Gemini no tiene modelos disponibles.")
    LLM_MODEL, EMB_MODELO, USAR_GEMINI = GEMINI_MODELOS[0], embs[0], True
    print(f"IA: Gemini · modelo {LLM_MODEL} · embeddings {EMB_MODELO}")


def embeber(textos, tipo="RETRIEVAL_DOCUMENT"):
    """Vectores de Gemini, en lotes de 100, normalizados para similitud coseno."""
    from google.genai import types
    vectores = []
    for k in range(0, len(textos), 100):
        lote = [t[:6000] for t in textos[k:k + 100]]
        for intento in range(5):
            try:
                r = GEMINI_CLIENT.models.embed_content(model=EMB_MODELO, contents=lote,
                                                       config=types.EmbedContentConfig(task_type=tipo))
                vectores += [e.values for e in r.embeddings]
                break
            except Exception as e:
                if intento == 4:
                    raise
                time.sleep(10 * (intento + 1))   # límite de solicitudes por minuto: esperar y reintentar
    v = np.asarray(vectores, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def sincronizar_documentos():
    import faiss
    from rank_bm25 import BM25Okapi
    with RAG.lock:
        archivos = listar_documentos()
        documentos, paginas = [], 0
        for a in archivos:
            try:
                secciones, n = extraer(a)
                paginas += n
                documentos += [{"text": f, "source": a["name"], "page": s["page"], "tipo": a["tipo"]}
                               for s in secciones for f in fragmentar_texto(s["text"])]
            except Exception as e:
                print(f"  Error leyendo {a['name']}: {e}")
        if not documentos:
            raise RuntimeError("No hay documentos para la IA (PDF, .ipynb o .docx) en la carpeta.")
        emb = embeber([d["text"] for d in documentos])
        indice = faiss.IndexFlatIP(emb.shape[1])
        indice.add(emb)
        RAG.documents, RAG.index = documentos, indice
        RAG.bm25 = BM25Okapi([re.findall(r"\w+", d["text"].lower()) for d in documentos])
        RAG.stats = {"pdf_files": sum(a["tipo"] == "pdf" for a in archivos),
                     "text_files": sum(a["tipo"] != "pdf" for a in archivos),
                     "chunks": len(documentos), "pages": paginas, "archivos": [a["name"] for a in archivos]}
        RAG.last_sync = time.strftime("%Y-%m-%d %H:%M")
        return (f"Biblioteca actualizada: {RAG.stats['pdf_files']} PDF + {RAG.stats['text_files']} "
                f"otros archivos, {len(documentos)} fragmentos.")


def preparar_ia():
    try:
        descargar_carpeta_drive()
        cargar_modelos_ia()
        print(sincronizar_documentos())
        RAG.listo = True
        RAG.estado = "IA lista."
        print("✅ Asistente IA listo")
    except Exception as e:
        RAG.estado = f"No se pudo preparar la IA: {e}"
        print("⚠", RAG.estado)


PROPIOS = ("entrega", "final_article", "moncayo", "agreda")


def es_propio(i):
    return any(p in RAG.documents[i]["source"].lower() for p in PROPIOS)


def pregunta_por_otro_autor(consulta):
    """True si la pregunta nombra a otro autor: 'et al', un año entre paréntesis o 'según Apellido'."""
    if re.search(r"agreda|moncayo|este estudio|nuestro estudio|the study", consulta.lower()):
        return False
    return bool(re.search(r"et al|\(\d{4}\)|seg[uú]n [A-ZÁÉÍÓÚ][a-záéíóúñ]+|according to [A-Z][a-z]+", consulta))


def busqueda_hibrida(consulta, k_sem=40, k_bm=40, k_final=4):
    vec = embeber([consulta], "RETRIEVAL_QUERY")
    _, idx_sem = RAG.index.search(vec, min(k_sem, len(RAG.documents)))
    tokens = re.findall(r"\w+", consulta.lower())
    idx_bm = []
    if tokens:
        sc = RAG.bm25.get_scores(tokens)
        idx_bm = [i for i in np.argsort(sc)[::-1][:k_bm] if sc[i] > 0]
    rrf = defaultdict(float)
    for rango, i in enumerate([i for i in idx_sem[0] if i >= 0], 1):
        rrf[int(i)] += 1 / (60 + rango)
    for rango, i in enumerate(idx_bm, 1):
        rrf[int(i)] += 1 / (60 + rango)
    otro_autor = pregunta_por_otro_autor(consulta)
    # Prioridad a los documentos de las autoras, salvo que la pregunta sea sobre otro autor
    puntaje = {i: v * (3 if es_propio(i) and not otro_autor else 1) for i, v in rrf.items()}
    # Siempre se incluyen fragmentos de la bibliografía (más si la pregunta nombra a otro autor)
    n_ext = max(1, k_final - 2) if otro_autor else max(1, k_final // 4)
    externos = [i for i in sorted(rrf, key=rrf.get, reverse=True) if not es_propio(i)][:n_ext]
    resto = [i for i in sorted(puntaje, key=puntaje.get, reverse=True) if i not in externos]
    elegidos = resto[:k_final - len(externos)] + externos
    return [RAG.documents[i] for i in elegidos]


SYSTEM_PROMPT = """
Eres el asistente de investigación del observatorio "Desocupación y delito en Pasto, 2019-2025".
Respondes sobre la investigación de Agreda y Moncayo (Universidad de Nariño) usando los fragmentos entregados.

Definiciones del estudio:
- Delitos patrimoniales = hurto a personas + hurto a motocicletas.
- Delitos violentos = lesiones personales + homicidios.
- Los documentos "entrega final" y "Final_Article_EN" son el artículo de las autoras y el .ipynb es su código.
  Los demás PDF son estudios de otros autores citados en la bibliografía.

Reglas:
- Responde en el mismo idioma de la pregunta, de forma clara y sencilla.
- Usa SOLO la información de los fragmentos. Si no está, dilo.
- Distingue lo que dice este estudio de lo que dicen otros autores.
- No inventes cifras ni autores, y no afirmes causalidad.
"""


def instruccion_final(consulta):
    en_ingles = re.search(r"\b(what|how|why|which|who|is|are|does|do|the|of)\b", consulta.lower())
    return ("Primero responde en una frase directa a la pregunta exacta, sobre el mismo tipo de delito que se "
            "pregunta. Después explica brevemente usando solo la evidencia de los fragmentos. "
            + ("IMPORTANT: Answer in English." if en_ingles else "Responde en español."))


def generar_respuesta(consulta, resultados, historial):
    return generar_respuesta_gemini(consulta, resultados, historial)


def generar_respuesta_gemini(consulta, resultados, historial):
    """Gemini lee más contexto (fragmentos completos) y razona mejor sobre tablas."""
    from google.genai import types
    global LLM_MODEL
    contexto = "\n\n".join(f"[FUENTE {i}] Archivo: {d['source']} | Página/sección: {d['page']}\n{d['text']}"
                           for i, d in enumerate(resultados, 1))
    previo = ""
    for m in historial[-4:]:
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            rol = "Usuario" if m.get("role") == "user" else "Asistente"
            previo += f"{rol}: {m['content'][:800]}\n"
    texto = (f"CONVERSACIÓN PREVIA:\n{previo or '(ninguna)'}\n\nFRAGMENTOS DE LOS DOCUMENTOS:\n\n{contexto}\n\n"
             f"PREGUNTA:\n{consulta}\n\n{instruccion_final(consulta)}")
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.1, max_output_tokens=8192)
    ultimo_error = None
    for modelo in [LLM_MODEL] + [m for m in GEMINI_MODELOS if m != LLM_MODEL]:
        try:
            r = GEMINI_CLIENT.models.generate_content(model=modelo, contents=texto, config=config)
            LLM_MODEL = modelo
            return (r.text or "").strip() or "No fue posible generar una respuesta."
        except Exception as e:          # si un modelo falla o llegó al límite, prueba el siguiente
            ultimo_error = e
    return f"No fue posible consultar Gemini: {ultimo_error}"


SALUDOS = r"^\s*[¡!]*\s*(hola|holi|holis|buen[oa]s?( d[ií]as| tardes| noches)?|hey|qu[eé] tal|saludos|hello|hi)[\s!.,?¿]*$"
GRACIAS = r"^\s*(gracias|muchas gracias|mil gracias|ok|okay|vale|perfecto|genial|thanks|thank you)[\s!.,]*$"


def responder_chat(mensaje, historial):
    historial = historial or []
    if not mensaje or not mensaje.strip():
        return historial, ""
    texto = mensaje.strip().lower()
    if re.match(SALUDOS, texto):
        if re.match(r"^\s*(hello|hi)\b", texto):
            respuesta = ("Hi! 👋 I'm the research assistant of the observatory on unemployment and crime in Pasto "
                         "(2019–2025). You can ask me about the data, the methodology or the results of the study.")
        else:
            respuesta = ("¡Hola! 👋 Soy el asistente de la investigación sobre desocupación y delito en Pasto (2019–2025). "
                         "Puedes preguntarme sobre los datos, la metodología, los modelos o los resultados del estudio. "
                         "Por ejemplo: *¿qué relación encontró la Binomial Negativa?* o *¿qué es la inercia del delito?*")
    elif re.match(GRACIAS, texto):
        respuesta = "¡Con gusto! 😊 Si tienes otra pregunta sobre la investigación, aquí estoy."
    else:
        try:
            if not RAG.listo:
                respuesta = f"⏳ {RAG.estado} Intente de nuevo en un momento."
            else:
                resultados = busqueda_hibrida(mensaje, k_final=8)
                respuesta = generar_respuesta(mensaje, resultados, historial)
                fuentes = []
                for d in resultados:
                    ref = f"- {d['source']}, pág./sección {d['page']}"
                    if ref not in fuentes:
                        fuentes.append(ref)
                respuesta += "\n\n**Fuentes consultadas:**\n" + "\n".join(fuentes)
        except Exception as e:
            respuesta = f"Error: {e}"
    historial += [{"role": "user", "content": mensaje}, {"role": "assistant", "content": respuesta}]
    return historial, ""


def estado_biblioteca():
    if not RAG.listo:
        return RAG.estado
    s = RAG.stats
    lista = "\n".join(f"- {n}" for n in s["archivos"][:20])
    return (f"| Indicador | Valor |\n|---|---:|\n| Archivos PDF | {s['pdf_files']} |\n"
            f"| Otros archivos | {s['text_files']} |\n| Fragmentos | {s['chunks']} |\n"
            f"| Modelo | {LLM_MODEL} |\n| Última actualización | {RAG.last_sync} |\n\n**Documentos:**\n{lista}")


def actualizar_biblioteca():
    if not RAG.listo:
        return RAG.estado, estado_biblioteca()
    try:
        descargar_carpeta_drive(forzar=True)
        return sincronizar_documentos(), estado_biblioteca()
    except Exception as e:
        return f"Error: {e}", estado_biblioteca()


if ACTIVAR_IA:
    threading.Thread(target=preparar_ia, daemon=True).start()


# =====================================================================
# OBSERVATORIO INTERACTIVO (Gradio)
# =====================================================================
import gradio as gr
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ANIOS = [str(a) for a in range(2019, 2026)]
COLORES = ["#7c3aed", "#db2777", "#4f46e5", "#a855f7", "#0d9488", "#c2410c", "#9333ea", "#0e7490", "#475569"]
OPC_VARS = [(NOMBRES[v], v) for v in NOMBRES]
OPC_X = [(NOMBRES[v], v) for v in TASAS]
OPC_Y = [(NOMBRES[v], v) for v in CONTEOS]
OPC_DELITO = [(v, k) for k, v in DELITOS.items()]


def fig_vacia(texto):
    fig = go.Figure()
    fig.add_annotation(text=texto, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=15))
    fig.update_layout(template="plotly_white", height=420, xaxis_visible=False, yaxis_visible=False)
    return fig


def filtrar(anio_ini, anio_fin):
    a, b = sorted([int(anio_ini), int(anio_fin)])
    return DF[(DF["anio"] >= a) & (DF["anio"] <= b)], a, b


def agregar(d, cols, frecuencia):
    """Mensual, trimestral o anual: los delitos se suman y las tasas se promedian."""
    if frecuencia == "Mensual":
        out = d[cols].copy()
        out.index = out.index.to_timestamp()
        return out
    reglas = {c: ("sum" if c in CONTEOS else "mean") for c in cols}
    if frecuencia == "Trimestral":
        out = d[cols].groupby(d.index.asfreq("Q")).agg(reglas)
        out.index = pd.PeriodIndex(out.index, freq="Q").to_timestamp()
    else:
        out = d[cols].groupby(d.index.year).agg(reglas)
        out.index = pd.to_datetime([f"{a}-01-01" for a in out.index])
    return out


def transformar(out, transformacion, frecuencia):
    if transformacion.startswith("Índice"):
        primer_anio = out.index.year.min()
        return out / out[out.index.year == primer_anio].mean() * 100
    if transformacion.startswith("Variación"):
        return out.pct_change({"Mensual": 12, "Trimestral": 4, "Anual": 1}[frecuencia]) * 100
    return out


def sombrear(fig, a, b, frecuencia):
    if a <= 2020 <= b and frecuencia != "Anual":
        fig.add_vrect(x0="2020-03-01", x1="2020-08-31", fillcolor="gray", opacity=0.15, line_width=0,
                      annotation_text="Cuarentena", annotation_position="top left")


# ------------------- OBJETIVO 1: EVOLUCIÓN -------------------
def grafico_tiempo(vars_sel, anio_ini, anio_fin, frecuencia, transformacion, media_movil, cuarentena):
    if not vars_sel:
        return fig_vacia("Seleccionen al menos una variable")
    d, a, b = filtrar(anio_ini, anio_fin)
    out = transformar(agregar(d, vars_sel, frecuencia), transformacion, frecuencia)
    original = transformacion.startswith("Valores")
    hay_mezcla = original and any(v in TASAS for v in vars_sel) and any(v in CONTEOS for v in vars_sel)
    fig = make_subplots(specs=[[{"secondary_y": hay_mezcla}]])
    ventana = {"Mensual": 12, "Trimestral": 4}.get(frecuencia)
    for i, v in enumerate(vars_sel):
        color = COLORES[i % len(COLORES)]
        eje2 = hay_mezcla and v in TASAS
        fig.add_trace(go.Scatter(x=out.index, y=out[v], name=NOMBRES[v], mode="lines+markers" if frecuencia == "Anual" else "lines",
                                 line=dict(color=color, width=2), opacity=0.45 if (media_movil and ventana) else 1),
                      secondary_y=eje2)
        if media_movil and ventana:
            fig.add_trace(go.Scatter(x=out.index, y=out[v].rolling(ventana, center=True).mean(),
                                     name=f"{NOMBRES[v]} (media móvil)", line=dict(color=color, width=3)),
                          secondary_y=eje2)
    if cuarentena:
        sombrear(fig, a, b, frecuencia)
    titulo_y = {"Valores originales": "Número de casos" if not all(v in TASAS for v in vars_sel) else "Valor",
                "Índice (primer año = 100)": "Índice (primer año del rango = 100)",
                "Variación anual (%)": "Variación frente al mismo período del año anterior (%)"}[transformacion]
    fig.update_yaxes(title_text=titulo_y, secondary_y=False)
    if hay_mezcla:
        fig.update_yaxes(title_text="Tasas (%) / salario", secondary_y=True)
    fig.update_layout(template="plotly_white", height=500, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.18),
                      title=f"Evolución {frecuencia.lower()}, {a}–{b}")
    return fig


def tabla_resumen(vars_sel, anio_ini, anio_fin):
    if not vars_sel:
        return pd.DataFrame()
    d, a, b = filtrar(anio_ini, anio_fin)
    filas = []
    for v in vars_sel:
        anual = d.groupby("anio")[v].agg("sum" if v in CONTEOS else "mean")
        fila = {"Variable": NOMBRES[v]}
        fila.update({str(k): round(x, 2) for k, x in anual.items()})
        if len(anual) > 1:
            if v in ["td_pen", "tso_pen"]:
                fila[f"Cambio {a}-{b}"] = f"{anual.iloc[-1] - anual.iloc[0]:+.2f} p.p."
            else:
                fila[f"Cambio {a}-{b}"] = f"{(anual.iloc[-1] / anual.iloc[0] - 1) * 100:+.1f} %"
        filas.append(fila)
    return pd.DataFrame(filas)


def comparar_dos(v1, v2, anio_ini, anio_fin, frecuencia, cuarentena):
    if not v1 or not v2 or v1 == v2:
        return fig_vacia("Elijan dos variables diferentes"), ""
    d, a, b = filtrar(anio_ini, anio_fin)
    out = agregar(d, [v1, v2], frecuencia)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=out.index, y=out[v1], name=NOMBRES[v1], line=dict(color=COLORES[0], width=2.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=out.index, y=out[v2], name=NOMBRES[v2], line=dict(color=COLORES[1], width=2.5, dash="dot")), secondary_y=True)
    fig.update_yaxes(title_text=NOMBRES[v1], secondary_y=False, title_font=dict(color=COLORES[0]))
    fig.update_yaxes(title_text=NOMBRES[v2], secondary_y=True, title_font=dict(color=COLORES[1]))
    if cuarentena:
        sombrear(fig, a, b, frecuencia)
    fig.update_layout(template="plotly_white", height=460, hovermode="x unified", legend=dict(orientation="h", y=-0.18))
    r = out[v1].corr(out[v2])
    texto = (f"**Correlación entre las dos series ({frecuencia.lower()}, {a}–{b}): r = {r:.2f}.** "
             "Es solo una asociación descriptiva; los modelos de la siguiente pestaña controlan otros factores.")
    return fig, texto


# ------------------- OBJETIVO 2: RELACIÓN -------------------
def dispersion(xvar, yvar, anio_ini, anio_fin, rezago, color_por):
    d, a, b = filtrar(anio_ini, anio_fin)
    k = int(rezago)
    datos = pd.DataFrame({"x": DF[xvar].shift(k), "y": DF[yvar], "anio": DF["anio"], "d_pandemia": DF["d_pandemia"]})
    datos = datos.loc[d.index].dropna()
    datos["Año"] = datos["anio"].astype(str)
    datos["Período"] = np.where(datos["d_pandemia"] == 1, "Cuarentena estricta", "Resto del período")
    datos["Mes"] = datos.index.astype(str)
    color = {"Año": "Año", "Cuarentena": "Período", "Sin color": None}[color_por]
    etiqueta_x = NOMBRES[xvar] + (f" (hace {k} meses)" if k else "")
    fig = px.scatter(datos, x="x", y="y", color=color, trendline="ols", trendline_scope="overall",
                     hover_data={"Mes": True}, labels={"x": etiqueta_x, "y": NOMBRES[yvar]},
                     template="plotly_white", color_discrete_sequence=COLORES)
    fig.update_layout(height=480, title=f"{NOMBRES[yvar]} frente a {etiqueta_x.lower()}")
    r, p = stats.pearsonr(datos["x"], datos["y"])
    fuerza = "débil" if abs(r) < 0.3 else "moderada" if abs(r) < 0.6 else "fuerte"
    sentido = "positiva" if r > 0 else "negativa"
    texto = (f"**Correlación de Pearson: r = {r:.3f} (p = {p:.4f}, n = {len(datos)} meses).** "
             f"Relación {sentido} y {fuerza}"
             f"{', estadísticamente significativa' if p < 0.05 else ', no significativa al 5 %'}. "
             "La correlación no controla estacionalidad, tendencia ni pandemia: para eso están los modelos de abajo.")
    return fig, texto


def resultado_modelo(delito, modelo, especificacion):
    try:
        res, vars_x = estimar(modelo, delito, especificacion)
    except Exception as e:
        return f"⚠ No se pudo estimar: {e}", pd.DataFrame()
    vtd = var_td(vars_x)
    b, se, p = res.params[vtd], res.bse[vtd], res.pvalues[vtd]
    lo, hi = efecto_pct(b - 1.96 * se), efecto_pct(b + 1.96 * se)
    if p < 0.10:
        interp = (f"Un aumento de **1 punto porcentual** en la tasa de desocupación se asocia con un cambio de "
                  f"**{efecto_pct(b):+.2f} %** en los {DELITOS[delito].lower()} del mismo mes "
                  f"(IC 95 %: {lo:+.2f} % a {hi:+.2f} %; p = {p:.4f}).")
    else:
        interp = (f"No se encuentra una asociación estadísticamente significativa entre la desocupación y los "
                  f"{DELITOS[delito].lower()} (efecto estimado {efecto_pct(b):+.2f} %, p = {p:.4f}).")
    if modelo == "MCO":
        ajuste = f"N = {int(res.nobs)} · R² = {res.rsquared:.3f} · R² ajustado = {res.rsquared_adj:.3f}"
        nota = "Variable dependiente: logaritmo de los delitos. Errores estándar Newey-West."
    else:
        ajuste = (f"N = {int(res.nobs)} · α = {res.params['alpha']:.4f} · "
                  f"pseudo-R² = {getattr(res, 'prsquared', np.nan):.3f}")
        nota = "Variable dependiente: número de delitos (conteo). El efecto se lee como (IRR − 1) × 100. Errores Newey-West."
    md = (f"### {modelo} · {DELITOS[delito]} · {especificacion}\n\n{interp}\n\n"
          f"<small>{ajuste}. {nota} Las dummies de mes y la tendencia son controles y no se interpretan.</small>")
    filas = []
    for v in res.params.index:
        if v.startswith("mes_"):
            continue
        filas.append({"Variable": NOMBRES_REG.get(v, v), "Coeficiente": round(res.params[v], 4),
                      "Error est.": round(res.bse[v], 4), "p-valor": round(res.pvalues[v], 4),
                      "Sig.": estrellas(res.pvalues[v]),
                      "Cambio %": (round(efecto_pct(res.params[v]), 2)
                                   if v not in ("const", "alpha", "ln_salario_real", "t") else None)})
    return md, pd.DataFrame(filas)


def comparar_especificaciones(delito, modelo):
    filas = []
    for nombre in especificaciones(delito):
        try:
            res, vars_x = estimar(modelo, delito, nombre)
            vtd = var_td(vars_x)
            b, p = res.params[vtd], res.pvalues[vtd]
            filas.append({"Especificación": nombre, "N": int(res.nobs),
                          "Efecto de +1 p.p. de desocupación (%)": round(efecto_pct(b), 2),
                          "p-valor": round(p, 4), "Sig.": estrellas(p)})
        except Exception as e:
            filas.append({"Especificación": nombre, "N": None, "Efecto de +1 p.p. de desocupación (%)": None,
                          "p-valor": None, "Sig.": f"error: {e}"})
    return pd.DataFrame(filas)


def grafico_comparacion_modelos(delito):
    """Como la Figura 4 del artículo: efecto de +1 p.p. de desocupación según el modelo."""
    ef = EF_ARDL[delito]
    filas = [("MCO estático", MCO[delito].params["td_pen"], MCO[delito].bse["td_pen"]),
             ("Binomial Negativa", NB[delito].params["td_pen"], NB[delito].bse["td_pen"]),
             ("ARDL corto plazo", ef["suma"], ef["se_suma"]),
             ("ARDL largo plazo", ef["LP"], ef["se_LP"])]
    fig = go.Figure()
    for i, (nombre, b, se) in enumerate(filas):
        c, lo, hi = efecto_pct(b), efecto_pct(b - 1.96 * se), efecto_pct(b + 1.96 * se)
        fig.add_trace(go.Scatter(x=[c], y=[nombre], mode="markers", marker=dict(size=13, color=COLORES[i]),
                                 error_x=dict(type="data", symmetric=False, array=[hi - c], arrayminus=[c - lo]),
                                 name=nombre, hovertemplate=f"{nombre}: %{{x:.2f}} % [{lo:.2f}; {hi:.2f}]<extra></extra>"))
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.update_layout(template="plotly_white", height=380, showlegend=False,
                      title=f"{DELITOS[delito]}: efecto de 1 p.p. más de desocupación según el modelo",
                      xaxis_title="Cambio en los delitos (%) con intervalo de confianza del 95 %",
                      yaxis=dict(autorange="reversed"))
    return fig


# ------------------- OBJETIVO 3: PERSISTENCIA -------------------
def resultado_ardl(delito):
    ef, res, ols = EF_ARDL[delito], ARDL[delito], ARDL_OLS[delito]
    bg = {k: acorr_breusch_godfrey(ols, nlags=k)[1] for k in [1, 3, 6, 12]}
    persistente = ef["p_rho"] < 0.05
    md = (f"### ARDL · {DELITOS[delito]}\n\n"
          f"- **Persistencia (ρ):** {ef['rho']:.3f} (p = {ef['p_rho']:.4f}). "
          + ("El delito de un mes depende del mes anterior: hay inercia." if persistente
             else "No hay evidencia de inercia: el delito de un mes no depende del anterior.")
          + f"\n- **Efecto de corto plazo** de +1 p.p. de desocupación: **{efecto_pct(ef['suma']):+.2f} %** (p = {ef['p_suma']:.4f})"
          + f"\n- **Efecto de largo plazo** (acumulado): **{efecto_pct(ef['LP']):+.2f} %** (p = {ef['p_LP']:.4f})"
          + f"\n\n<small>N = {int(res.nobs)} · R² = {res.rsquared:.3f} · Breusch-Godfrey (p-valor): "
          + ", ".join(f"{k} rezagos = {v:.3f}" for k, v in bg.items()) + "</small>")
    if min(bg.values()) < 0.05:
        md += ("\n\n⚠ **Los residuos muestran autocorrelación**, por lo que este ARDL no se considera confiable; "
               "para este delito se mantiene como resultado principal el modelo estático (pestaña anterior).")
    filas = [{"Variable": NOMBRES_REG.get(v, v), "Coeficiente": round(res.params[v], 4),
              "Error est.": round(res.bse[v], 4), "p-valor": round(res.pvalues[v], 4), "Sig.": estrellas(res.pvalues[v])}
             for v in res.params.index if not v.startswith("mes_")]
    return md, pd.DataFrame(filas)


def grafico_acf(variable, nlags):
    n = int(nlags)
    valores = acf(DF[variable], nlags=n)
    banda = 1.96 / np.sqrt(len(DF))
    fig = go.Figure(go.Bar(x=list(range(1, n + 1)), y=valores[1:], marker_color=COLORES[0],
                           hovertemplate="Rezago %{x}: %{y:.3f}<extra></extra>"))
    fig.add_hrect(y0=-banda, y1=banda, fillcolor="gray", opacity=0.15, line_width=0)
    fig.update_layout(template="plotly_white", height=380,
                      title=f"Autocorrelación de {NOMBRES[variable].lower()}: ¿se parece cada mes a los anteriores?",
                      xaxis_title="Meses de rezago", yaxis_title="Autocorrelación")
    return fig


def tabla_granger(nw):
    return GRANGER[GRANGER["Rezagos NW"] == int(nw)].drop(columns="Rezagos NW")


def grafico_irf(delito, direccion):
    if delito not in IRF:              # se calcula la primera vez que se pide (ahorra tiempo al arrancar)
        IRF[delito] = escalar_irf(VARS[delito])
    if direccion == "td":
        resp, lo, hi = IRF[delito]["del_a_td"]
        titulo = f"Respuesta de los {DELITOS[delito].lower()} (%) a 1 p.p. más de desocupación"
        eje = "Cambio en los delitos (%)"
    else:
        resp, lo, hi = IRF[delito]["td_a_del"]
        titulo = f"Respuesta de la desocupación (p.p.) a un aumento del 10 % en los {DELITOS[delito].lower()}"
        eje = "Cambio en la desocupación (p.p.)"
    meses = list(range(len(resp)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=meses + meses[::-1], y=list(hi) + list(lo)[::-1], fill="toself",
                             fillcolor="rgba(124,58,237,0.15)", line=dict(width=0), name="IC 95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=meses, y=resp, mode="lines+markers", line=dict(color=COLORES[0], width=2.5), name="Respuesta"))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(template="plotly_white", height=420, title=titulo,
                      xaxis_title="Meses después del choque", yaxis_title=eje)
    return fig


# ------------------- DATOS -------------------
COLS_DATOS = [c for c in COLUMNAS_ORIGINALES if c != "fecha" and not c.startswith("mes_")]
DICCIONARIO = pd.DataFrame([
    ["hurto_personas, hurto_motos, lesiones, homicidios", "Número de casos al mes, zona urbana de Pasto", "Casos",
     "Observatorio del Delito – Subsecretaría de Seguridad y Convivencia Ciudadana de Pasto (cotejado con SIEDCO)"],
    ["patrimoniales", "Hurto a personas + hurto a motocicletas", "Casos", "Cálculo propio"],
    ["violentos", "Lesiones personales + homicidios", "Casos", "Cálculo propio"],
    ["ln_*", "Logaritmo natural de la variable", "Log", "Cálculo propio"],
    ["td_pen, tso_pen", "Tasas de desocupación y subocupación mensuales (desagregadas de trimestres móviles por mínimos cuadrados penalizados)",
     "%", "DANE – GEIH; cálculo propio"],
    ["td_central, tso_central", "Tasas en trimestre móvil asignadas al mes central (robustez)", "%", "DANE – GEIH"],
    ["salario_real", "SMMLV deflactado por el IPC de Pasto (base dic-2018 = 100)", "Pesos de dic-2018", "DANE – IPC; cálculo propio"],
    ["t", "Tendencia lineal (1 a 84)", "—", "Cálculo propio"],
    ["mes_02 … mes_12", "Dummies de mes (estacionalidad)", "0/1", "Cálculo propio"],
    ["d_pandemia", "Cuarentena estricta: marzo a agosto de 2020", "0/1", "Cálculo propio"],
    ["d_sep2022", "Cambio de nivel desde septiembre de 2022", "0/1", "Cálculo propio"],
    ["d_imput_tso", "Meses de subocupación de 2020 completados por interpolación PCHIP", "0/1", "Cálculo propio"],
    ["d_paro_2021", "Paro nacional: abril a junio de 2021", "0/1", "Cálculo propio"],
], columns=["Variable", "Descripción", "Unidad", "Fuente"])


def tabla_datos(cols, anio_ini, anio_fin):
    d, a, b = filtrar(anio_ini, anio_fin)
    cols = cols or COLS_DATOS
    out = d[cols].copy()
    out.insert(0, "fecha", out.index.astype(str))
    ruta = os.path.join(os.getcwd(), f"observatorio_pasto_{a}_{b}.csv")
    out.to_csv(ruta, index=False, encoding="utf-8-sig")
    return out, ruta


# ------------------- INTERFAZ -------------------
CSS = """
.gradio-container { font-family: 'Inter', system-ui, sans-serif !important; max-width: 1250px !important; }
footer { display: none !important; }
.hero { background: linear-gradient(135deg, #4c1d95 0%, #6d28d9 55%, #9333ea 100%); padding: 26px 30px;
        border-radius: 16px; margin-bottom: 14px; }
.hero h1, .hero p { color: white !important; }
.kpi { background: white; border: 1px solid #e9d5ff; border-radius: 12px; padding: 14px; text-align: center; }
.kpi-v { font-size: 1.55rem; font-weight: 700; color: #7c3aed; margin: 4px 0; }
.kpi-l { font-size: 0.8rem; color: #64748b; }
"""
TEMA = gr.themes.Soft(primary_hue="purple", secondary_hue="violet", neutral_hue="slate")
GR_MAYOR = int(gr.__version__.split(".")[0])
kw_blocks, kw_launch = {"title": TITULO}, {}
if GR_MAYOR >= 6:
    kw_launch.update(theme=TEMA, css=CSS)
else:
    kw_blocks.update(theme=TEMA, css=CSS)


def kpi(valor, etiqueta, detalle):
    return f'<div class="kpi"><div class="kpi-l">{etiqueta}</div><div class="kpi-v">{valor}</div><div class="kpi-l">{detalle}</div></div>'


with gr.Blocks(**kw_blocks) as demo:
    gr.HTML(f"""<div class="hero"><h1 style="margin:0;font-size:1.8rem;">{TITULO}</h1>
        <p style="margin:8px 0 0 0;opacity:.95;font-size:1.05rem;">{SUBTITULO}</p>
        <p style="margin:8px 0 0 0;opacity:.85;font-size:.9rem;">Datos mensuales 2019–2025 (84 meses) ·
        {' · '.join(AUTORAS)}</p></div>""")
    gr.HTML(f"""<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px;">
        {kpi(f"{KPI['td_max']:.1f} %", "Desocupación más alta", f"en {KPI['td_max_mes']} (pandemia)")}
        {kpi(f"{KPI['td_ultima']:.1f} %", "Desocupación en dic-2025", "último dato del período")}
        {kpi(f"{KPI['var_pat']:+.1f} %", "Delitos patrimoniales", "2025 frente a 2019")}
        {kpi(f"{KPI['var_vio']:+.1f} %", "Delitos violentos", "2025 frente a 2019")}</div>""")

    with gr.Tabs():
        # ---------- INICIO ----------
        with gr.Tab("🏠 Inicio"):
            gr.Markdown(f"""
### La pregunta
¿Cuál es la relación entre la tasa de desocupación y los delitos patrimoniales y violentos en la zona urbana
de Pasto durante el período 2019–2025?

### Qué encontrará en este observatorio
| Apartado | Qué responde |
|---|---|
| **📈 Desempleo y delito en el tiempo** | ¿Cómo cambiaron la desocupación y los delitos entre 2019 y 2025? |
| **🔍 ¿Más desempleo, más delito?** | ¿Los meses con más desocupación tienen más o menos delitos? (MCO y Binomial Negativa) |
| **⏳ La inercia del delito** | ¿El delito de un mes depende del anterior? ¿La relación va en ambos sentidos? (ARDL, VAR y Granger) |
| **🗂️ Datos y fuentes** | Consultar y descargar los datos, el diccionario de variables y las fuentes |
| **🤖 Pregúntale a la investigación** | Asistente de IA que responde con base en el artículo y el código |

### Hallazgo principal
Según la Binomial Negativa, un punto porcentual más de desocupación se asocia con un cambio de
**{KPI['nb_pat']:+.2f} %** en los delitos patrimoniales y de **{KPI['nb_vio']:+.2f} %** en los violentos.

---
**Autoras:** {' · '.join(AUTORAS)}
{CURSO}
""")

        # ---------- OBJETIVO 1 ----------
        with gr.Tab("📈 Desempleo y delito en el tiempo"):
            gr.Markdown("Elija las variables, el período y cómo quiere verlas. La gráfica se actualiza sola.")
            with gr.Row():
                o1_vars = gr.Dropdown(OPC_VARS, value=["td_pen", "patrimoniales", "violentos"], multiselect=True,
                                      label="Variables", scale=3)
                o1_ini = gr.Dropdown(ANIOS, value="2019", label="Desde", scale=1)
                o1_fin = gr.Dropdown(ANIOS, value="2025", label="Hasta", scale=1)
            with gr.Row():
                o1_frec = gr.Radio(["Mensual", "Trimestral", "Anual"], value="Mensual", label="Frecuencia")
                o1_trans = gr.Radio(["Valores originales", "Índice (primer año = 100)", "Variación anual (%)"],
                                    value="Índice (primer año = 100)", label="Forma de mostrar")
                with gr.Column():
                    o1_mm = gr.Checkbox(value=False, label="Agregar media móvil (tendencia)")
                    o1_cuar = gr.Checkbox(value=True, label="Sombrear la cuarentena (mar-ago 2020)")
            o1_fig = gr.Plot()
            gr.Markdown("<small>El índice permite comparar en la misma escala variables con unidades distintas. "
                        "Con valores originales, las tasas se muestran en el eje derecho. Delitos: conteos sin ajuste por población. "
                        "Fuente: DANE (GEIH) y Subsecretaría de Seguridad y Convivencia Ciudadana de Pasto.</small>")
            gr.Markdown("#### Resumen por año")
            o1_tabla = gr.Dataframe(interactive=False)

            gr.Markdown("### Comparar dos variables")
            with gr.Row():
                o1_v1 = gr.Dropdown(OPC_VARS, value="td_pen", label="Variable (eje izquierdo)")
                o1_v2 = gr.Dropdown(OPC_VARS, value="hurto_personas", label="Variable (eje derecho)")
            o1_fig2 = gr.Plot()
            o1_txt2 = gr.Markdown()

            ent1 = [o1_vars, o1_ini, o1_fin, o1_frec, o1_trans, o1_mm, o1_cuar]
            ent1b = [o1_v1, o1_v2, o1_ini, o1_fin, o1_frec, o1_cuar]
            for c in ent1:
                c.change(grafico_tiempo, ent1, o1_fig)
            for c in [o1_vars, o1_ini, o1_fin]:
                c.change(tabla_resumen, [o1_vars, o1_ini, o1_fin], o1_tabla)
            for c in ent1b:
                c.change(comparar_dos, ent1b, [o1_fig2, o1_txt2])

        # ---------- OBJETIVO 2 ----------
        with gr.Tab("🔍 ¿Más desempleo, más delito?"):
            gr.Markdown("### Explorar la relación")
            with gr.Row():
                o2_x = gr.Dropdown(OPC_X, value="td_pen", label="Variable del mercado laboral (eje X)")
                o2_y = gr.Dropdown(OPC_Y, value="patrimoniales", label="Delito (eje Y)")
                o2_color = gr.Radio(["Año", "Cuarentena", "Sin color"], value="Año", label="Colorear puntos por")
            with gr.Row():
                o2_ini = gr.Dropdown(ANIOS, value="2019", label="Desde")
                o2_fin = gr.Dropdown(ANIOS, value="2025", label="Hasta")
                o2_rez = gr.Slider(0, 6, value=0, step=1, label="Comparar con la desocupación de hace ... meses")
            o2_fig = gr.Plot()
            o2_txt = gr.Markdown()

            gr.Markdown("### Resultados de los modelos")
            with gr.Row():
                o2_del = gr.Radio(OPC_DELITO, value="patrimoniales", label="Tipo de delito")
                o2_mod = gr.Radio(["MCO", "Binomial Negativa"], value="Binomial Negativa", label="Modelo")
                o2_spec = gr.Dropdown(list(especificaciones("patrimoniales")), value="Modelo principal",
                                      label="Especificación (robustez)")
            o2_md = gr.Markdown()
            o2_coef = gr.Dataframe(interactive=False, label="Coeficientes (sin dummies de mes)")
            gr.Markdown("#### ¿El resultado se mantiene si cambia el modelo? (todas las especificaciones)")
            o2_comp = gr.Dataframe(interactive=False)
            gr.Markdown("<small>Las pruebas 'Sin…' excluyen esos meses de la muestra (por eso cambia N). "
                        "La de trimestre móvil usa delitos y desocupación en trimestres móviles asignados al mes central. "
                        "La versión con trimestres sin traslape (28 observaciones) está en el notebook de la investigación.</small>")
            o2_forest = gr.Plot()

            ent2 = [o2_x, o2_y, o2_ini, o2_fin, o2_rez, o2_color]
            for c in ent2:
                c.change(dispersion, ent2, [o2_fig, o2_txt])
            o2_del.change(lambda d: gr.Dropdown(choices=list(especificaciones(d)), value="Modelo principal"),
                          o2_del, o2_spec)
            for c in [o2_del, o2_mod, o2_spec]:
                c.change(resultado_modelo, [o2_del, o2_mod, o2_spec], [o2_md, o2_coef])
            for c in [o2_del, o2_mod]:
                c.change(comparar_especificaciones, [o2_del, o2_mod], o2_comp)
            o2_del.change(grafico_comparacion_modelos, o2_del, o2_forest)

        # ---------- OBJETIVO 3 ----------
        with gr.Tab("⏳ La inercia del delito"):
            with gr.Row():
                o3_del = gr.Radio(OPC_DELITO, value="patrimoniales", label="Tipo de delito")
            with gr.Tabs():
                with gr.Tab("Persistencia y efectos (ARDL)"):
                    o3_md = gr.Markdown()
                    o3_coef = gr.Dataframe(interactive=False, label="Coeficientes ARDL (sin dummies de mes)")
                    gr.Markdown("#### ¿Cada mes se parece a los anteriores?")
                    with gr.Row():
                        o3_var = gr.Dropdown(OPC_VARS, value="patrimoniales", label="Variable")
                        o3_lags = gr.Slider(1, 24, value=12, step=1, label="Meses de rezago")
                    o3_acf = gr.Plot()
                    gr.Markdown("<small>Las barras fuera de la franja gris indican que la variable depende de sus "
                                "meses anteriores (inercia).</small>")
                with gr.Tab("¿Quién predice a quién? (Granger)"):
                    gr.Markdown("La prueba de Granger revisa si los meses anteriores de una variable ayudan a predecir la otra. "
                                "No es causalidad en sentido estricto. Se usan errores Newey-West por la autocorrelación de los residuos del VAR.")
                    o3_nw = gr.Radio([3, 6], value=3, label="Rezagos de Newey-West")
                    o3_gr = gr.Dataframe(interactive=False)
                with gr.Tab("Respuesta a un choque (impulso-respuesta)"):
                    o3_dir = gr.Radio([("Desocupación → delito", "td"), ("Delito → desocupación", "del")],
                                      value="td", label="Dirección del choque")
                    o3_irf = gr.Plot()
                    gr.Markdown("<small>La franja muestra el intervalo de confianza del 95 % (Monte Carlo, 1.000 repeticiones). "
                                "Si incluye el cero, la respuesta no es significativa en ese mes.</small>")
            o3_del.change(resultado_ardl, o3_del, [o3_md, o3_coef])
            for c in [o3_del, o3_dir]:
                c.change(grafico_irf, [o3_del, o3_dir], o3_irf)
            for c in [o3_var, o3_lags]:
                c.change(grafico_acf, [o3_var, o3_lags], o3_acf)
            o3_nw.change(tabla_granger, o3_nw, o3_gr)

        # ---------- DATOS ----------
        with gr.Tab("🗂️ Datos y fuentes"):
            with gr.Row():
                d_cols = gr.Dropdown(COLS_DATOS, value=["td_pen", "tso_pen", "salario_real", "hurto_personas",
                                                        "hurto_motos", "lesiones", "homicidios"],
                                     multiselect=True, label="Columnas", scale=3)
                d_ini = gr.Dropdown(ANIOS, value="2019", label="Desde", scale=1)
                d_fin = gr.Dropdown(ANIOS, value="2025", label="Hasta", scale=1)
            d_tabla = gr.Dataframe(interactive=False)
            d_file = gr.File(label="Descargar lo seleccionado (CSV)")
            gr.Markdown("### Diccionario de variables")
            gr.Dataframe(DICCIONARIO, interactive=False, wrap=True)
            gr.Markdown("### Fuentes\n" + "\n".join(f"- [{k}]({v})" for k, v in ENLACES.items()) +
                        "\n- Observatorio del Delito – Subsecretaría de Seguridad y Convivencia Ciudadana de Pasto (base propia, zona urbana)")
            for c in [d_cols, d_ini, d_fin]:
                c.change(tabla_datos, [d_cols, d_ini, d_fin], [d_tabla, d_file])

        # ---------- IA ----------
        with gr.Tab("🤖 Pregúntale a la investigación"):
            with gr.Row():
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(height=500, show_label=False,
                                         **({"type": "messages"} if GR_MAYOR == 5 else {}))
                    with gr.Row():
                        entrada = gr.Textbox(placeholder="Pregunte sobre los datos, la metodología o los resultados "
                                                         "(también en inglés)...", lines=2, scale=8, show_label=False)
                        enviar = gr.Button("Enviar", variant="primary", scale=1)
                    gr.Examples(["¿Qué relación encontró la Binomial Negativa entre la desocupación y los delitos patrimoniales?",
                                 "¿Por qué no se usó la informalidad como variable?",
                                 "¿Cómo se pasaron los trimestres móviles de la GEIH a datos mensuales?",
                                 "¿Qué mostró la prueba de causalidad de Granger?",
                                 "What are the main limitations of the study?"], inputs=entrada)
                    limpiar = gr.Button("Nueva conversación")
                with gr.Column(scale=1):
                    gr.Markdown("### Biblioteca")
                    actualizar = gr.Button("Actualizar documentos")
                    sync_txt = gr.Markdown()
                    estado = gr.Markdown(estado_biblioteca())
                    ver_estado = gr.Button("Ver estado de la IA", size="sm")
                    gr.Markdown("<small>Las respuestas se generan solo con los documentos de la investigación y "
                                "citan la fuente. Verifique los datos importantes en el artículo.</small>")
            enviar.click(responder_chat, [entrada, chatbot], [chatbot, entrada])
            entrada.submit(responder_chat, [entrada, chatbot], [chatbot, entrada])
            actualizar.click(actualizar_biblioteca, outputs=[sync_txt, estado])
            limpiar.click(lambda: [], outputs=chatbot)
            ver_estado.click(estado_biblioteca, outputs=estado)

    gr.HTML(f"""<div style="text-align:center;margin-top:22px;padding:14px;color:#64748b;font-size:.85rem;border-top:1px solid #e2e8f0;">
        {TITULO} · {' · '.join(AUTORAS)}<br>{CURSO}</div>""")

    # Dibujar todo al abrir la página
    demo.load(grafico_tiempo, ent1, o1_fig)
    demo.load(tabla_resumen, [o1_vars, o1_ini, o1_fin], o1_tabla)
    demo.load(comparar_dos, ent1b, [o1_fig2, o1_txt2])
    demo.load(dispersion, ent2, [o2_fig, o2_txt])
    demo.load(resultado_modelo, [o2_del, o2_mod, o2_spec], [o2_md, o2_coef])
    demo.load(comparar_especificaciones, [o2_del, o2_mod], o2_comp)
    demo.load(grafico_comparacion_modelos, o2_del, o2_forest)
    demo.load(resultado_ardl, o3_del, [o3_md, o3_coef])
    demo.load(grafico_acf, [o3_var, o3_lags], o3_acf)
    demo.load(tabla_granger, o3_nw, o3_gr)
    demo.load(grafico_irf, [o3_del, o3_dir], o3_irf)
    demo.load(tabla_datos, [d_cols, d_ini, d_fin], [d_tabla, d_file])
    demo.load(estado_biblioteca, None, estado)

print("\n🚀 Abriendo el observatorio...")
kw_launch["share"] = EN_COLAB          # en Colab da un enlace .gradio.live
if not EN_COLAB:                       # Render (u otra nube): escuchar en el puerto que asigna la plataforma
    kw_launch["server_name"] = "0.0.0.0"
    kw_launch["server_port"] = int(os.environ.get("PORT", 7860))
if EN_COLAB:
    kw_launch["debug"] = True
try:
    demo.queue().launch(**kw_launch)
except TypeError:
    kw_launch.pop("theme", None); kw_launch.pop("css", None)
    demo.queue().launch(**kw_launch)