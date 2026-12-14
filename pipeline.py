"""Pipeline v4 — aridização em Patos-PB (INMET 82791 + A321 + MODIS MOD13Q1).

Entrada  : CSV bruto do BDMEP/INMET (estação convencional) e CSV de índices de
           vegetação em composições de 16 dias (colunas: data, ndvi, evi, savi).
           Opcional: CSV do BDMEP da estação automática A321 (--inmet-auto),
           usado apenas para preencher dias sem dado da convencional.
Saída    : resultados/v4.json, tabelas/*.tex (fragmentos `tabular` para o
           documento) e figuras/*.png.

Uso:
    python pipeline.py --inmet dados_82791.csv --veg indices_vegetacao.csv --out saida/
    python pipeline.py --inmet dados_82791.csv --inmet-auto dados_A321.csv --veg ... --out saida/
    python pipeline.py ... --modo v3     # reproduz o notebook v3 (verificação)

Mudanças em relação à v3 (cada uma controlada por um campo de `Config`):
  1. Sem imputação climatológica: falhas permanecem ausentes (com A321, um dia
     sem dado na convencional recebe a medição daquele mesmo dia na automática,
     a ~3 km; Tmax, Tmin e UR com correção de viés mensal). A completude é
     medida por VALORES VÁLIDOS (não por datas presentes no arquivo), por
     variável, por ano e por mês. Precipitação nunca é imputada.
  2. Tmed do Hargreaves-Samani = (Tmax+Tmin)/2 (FAO-56, eq. 52), não a média
     compensada do INMET.
  3. Projeção do IA ancorada na reta de Sen (intercepto de Theil-Sen), não no
     último valor observado.
  4. Mann-Kendall modificado (Hamed & Rao, 1998) reportado junto ao MK clássico.
  5. E1: NDVI(t) previsto apenas com clima defasado (t-1...t-3, acumulados de
     chuva 1/3/6 meses), sem EVI/SAVI; variante com NDVI(t-1).
  6. E2: ETo(t+h), h=1 e 7 dias, com variáveis disponíveis até o dia t;
     sem dia da semana.
  7. Baselines sem aprendizado (persistência e climatologia ajustada só no
     treino), skill score, busca de hiperparâmetros por TimeSeriesSplit com
     `gap`, importância por permutação no teste e correlação de Spearman.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# Configuração
# =============================================================================


@dataclass
class Config:
    modo: str = "v4"                       # "v4" ou "v3" (reprodução do notebook v3)
    lat_graus: float = -7.05361111         # estação convencional 82791
    ano_inicio: int = 2000
    ano_fim: int = 2025
    # --- completude (v4) ---
    completude_anual_min: float = 0.90     # fração de dias válidos no ano
    completude_mensal_min_p: float = 0.90  # mês de chuva só é válido se >= 90% dos dias
    completude_mensal_min: float = 0.70    # demais variáveis (médias)
    # --- preenchimento pela estação automática ---
    anos_vies: tuple = (2012, 2017)        # referência do viés; antes de todo período de teste
    # --- ETo ---
    tmed_hargreaves: str = "tmax_tmin"     # "tmax_tmin" (FAO-56) ou "compensada" (v3)
    # --- projeção ---
    ancora_projecao: str = "reta_sen"      # "reta_sen" (v4) ou "ultimo_valor" (v3)
    anos_projecao: tuple = (2035, 2050)
    # --- modelagem ---
    frac_teste: float = 0.20
    n_splits_cv: int = 5
    n_repeats_permutacao: int = 30
    random_state: int = 42
    horizontes_e2: tuple = (1, 7)

    def __post_init__(self):
        if self.modo == "v3":
            self.tmed_hargreaves = "compensada"
            self.ancora_projecao = "ultimo_valor"


# =============================================================================
# 1. Carga do CSV bruto do INMET (sem imputação)
# =============================================================================

_COLUMN_MAP = {
    "data medicao": "data",
    "data": "data",
    "precipitacao total, diario(mm)": "precipitacao_mm",
    "temperatura maxima, diaria(°c)": "temp_max_c",
    "temperatura minima, diaria(°c)": "temp_min_c",
    "temperatura media compensada, diaria(°c)": "temp_media_comp_c",
    "umidade relativa do ar, media diaria(%)": "umidade_rel_pct",
    "evaporacao do piche, diaria(mm)": "evaporacao_piche_mm",
    "insolacao total, diario(h)": "insolacao_h",
    "vento, velocidade media diaria(m/s)": "vento_ms",
    # estação automática A321 (BDMEP)
    "precipitacao total, diario(aut)(mm)": "precipitacao_mm",
    "temperatura maxima, diaria(aut)(°c)": "temp_max_c",
    "temperatura minima, diaria(aut)(°c)": "temp_min_c",
    "umidade relativa do ar, media diaria(aut)(%)": "umidade_rel_pct",
}

VARS_CLIMA = ["precipitacao_mm", "temp_max_c", "temp_min_c", "temp_media_comp_c",
              "umidade_rel_pct", "insolacao_h", "vento_ms"]


def _normalizar_nome(col: str) -> str:
    c = unicodedata.normalize("NFKD", col.strip().lower())
    c = "".join(ch for ch in c if not unicodedata.combining(ch) or ch == "°")
    c = c.replace("º", "°")
    c = re.sub(r"\s+", " ", c)
    c = re.sub(r"\s+\(", "(", c)
    return c.strip()


def _linha_cabecalho(caminho: str, encoding: str) -> int:
    with open(caminho, encoding=encoding, errors="replace") as fh:
        for i, linha in enumerate(fh):
            if linha.lower().startswith("data") and ";" in linha:
                return i
            if i > 50:
                break
    return 10


def carregar_inmet(caminho: str) -> pd.DataFrame:
    """Lê o CSV do BDMEP e devolve um DataFrame diário reindexado ao calendário
    completo. Falhas ficam como NaN (inclusive datas ausentes no arquivo)."""
    enc = "utf-8"
    try:
        open(caminho, encoding=enc).read()
    except UnicodeDecodeError:
        enc = "latin-1"
    skip = _linha_cabecalho(caminho, enc)
    df = pd.read_csv(caminho, skiprows=skip, sep=";", decimal=",", encoding=enc,
                     na_values=["null", "NULL", ""], on_bad_lines="skip")
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    df = df.dropna(axis=1, how="all")
    df = df.rename(columns={c: _normalizar_nome(c) for c in df.columns})
    df = df.rename(columns={k: v for k, v in _COLUMN_MAP.items() if k in df.columns})
    if "data" not in df.columns:
        raise ValueError(f"coluna de data não encontrada: {list(df.columns)}")
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df = df.dropna(subset=["data"]).drop_duplicates("data").set_index("data").sort_index()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c].astype(str).str.strip().str.replace(",", ".", regex=False),
                                  errors="coerce")
    df["no_arquivo"] = True
    calendario = pd.date_range(df.index.min(), df.index.max(), freq="D", name="data")
    df = df.reindex(calendario).reset_index()
    df["no_arquivo"] = df["no_arquivo"].fillna(False).astype(bool)
    df["ano"] = df["data"].dt.year
    df["mes"] = df["data"].dt.month
    df["dia_ano"] = df["data"].dt.day_of_year
    return df


# Faixas fisicamente plausíveis para médias/totais DIÁRIOS em Patos-PB. Valores
# fora delas são tratados como falha (só na v4; o modo v3 lê o arquivo como está).
FAIXAS_PLAUSIVEIS = {"precipitacao_mm": (0, 300), "temp_max_c": (15, 45), "temp_min_c": (5, 35),
                     "temp_media_comp_c": (10, 40), "umidade_rel_pct": (10, 100)}


def controle_plausibilidade(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    qc = {}
    for v, (lo, hi) in FAIXAS_PLAUSIVEIS.items():
        if v in df.columns:
            ruim = df[v].notna() & ((df[v] < lo) | (df[v] > hi))
            qc[v] = int(ruim.sum()); df.loc[ruim, v] = np.nan
    if {"temp_max_c", "temp_min_c"} <= set(df.columns):
        inv = df["temp_max_c"] < df["temp_min_c"]
        qc["tmax_menor_que_tmin"] = int(inv.sum()); df.loc[inv, ["temp_max_c", "temp_min_c"]] = np.nan
    return df, qc


def tabela_faltantes(df: pd.DataFrame, variaveis=None) -> pd.DataFrame:
    """% de dias SEM valor válido por variável e ano (calendário completo)."""
    variaveis = [v for v in (variaveis or VARS_CLIMA) if v in df.columns]
    falt = df.groupby("ano")[variaveis].apply(lambda g: g.isna().mean() * 100)
    falt["dias_no_ano"] = df.groupby("ano")["data"].size()
    return falt.reset_index()


# =============================================================================
# 1b. Segunda estação (automática A321): concordância e preenchimento
# =============================================================================

VARS_AUTO = ["precipitacao_mm", "temp_max_c", "temp_min_c", "umidade_rel_pct"]
VARS_CORRIGIDAS = ["temp_max_c", "temp_min_c", "umidade_rel_pct"]  # chuva entra sem correção


def concordancia(conv: pd.DataFrame, auto: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara as estações nos períodos em comum (diferença = automática - convencional).
    Chuva: totais mensais de meses com >= 90% dos dias válidos nas duas, somando
    só os dias em que ambas mediram. Retorna (resumo, diferença média por ano)."""
    c, a = conv.set_index("data"), auto.set_index("data")
    idx = c.index.intersection(a.index)
    c, a = c.loc[idx], a.loc[idx]
    linhas = []
    for v in VARS_AUTO:
        par = pd.DataFrame({"c": c[v], "a": a[v]}).dropna()
        escala = "diária"
        if v == "precipitacao_mm":
            g = par.groupby([par.index.year, par.index.month])
            completos = g.size()[g.size() >= 0.9 * 30].index
            par, escala = g.sum().loc[completos], "mensal"
        dif = par["a"] - par["c"]
        linhas.append({"variavel": v, "escala": escala, "n": len(par), "vies": float(dif.mean()),
                       "mae": float(dif.abs().mean()), "r": float(par["a"].corr(par["c"]))})
    dif = (a[VARS_CORRIGIDAS] - c[VARS_CORRIGIDAS])
    anual = dif.groupby(dif.index.year).mean()
    anual["dias_tmin"] = dif["temp_min_c"].groupby(dif.index.year).count()
    return pd.DataFrame(linhas), anual.rename_axis("ano").reset_index()


def preencher_com_automatica(conv: pd.DataFrame, auto: pd.DataFrame, cfg: Config,
                             corrigir_vies: bool = True, substituir_desde: int | None = None
                             ) -> tuple[pd.DataFrame, dict]:
    """Série adotada: convencional; nos dias sem dado, o valor do mesmo dia na
    automática. O viés mensal (automática - convencional) de Tmax, Tmin e UR é
    estimado só nos anos `cfg.anos_vies`. `substituir_desde` (sensibilidade) troca
    também os valores válidos de Tmin e UR da convencional a partir desse ano.
    A temperatura média compensada é descartada (definição diferente entre
    estações): a série combinada usa (Tmax+Tmin)/2."""
    c, a = conv.set_index("data").copy(), auto.set_index("data").reindex(conv["data"])
    ref = (c.index.year >= cfg.anos_vies[0]) & (c.index.year <= cfg.anos_vies[1])
    preenchidos = {}
    for v in VARS_AUTO:
        cand = a[v].copy()
        if corrigir_vies and v in VARS_CORRIGIDAS:
            vies = (a[v] - c[v])[ref].groupby(c.index[ref].month).mean()
            if len(vies) < 12 or vies.isna().any():
                raise ValueError(f"sem dias em comum suficientes para estimar o viés de {v}")
            cand = cand - pd.Series(c.index.month, index=c.index).map(vies)
            if v == "umidade_rel_pct":
                cand = cand.clip(upper=100)
        usar = c[v].isna() & cand.notna()
        if substituir_desde and v in ("temp_min_c", "umidade_rel_pct"):
            usar |= (c.index.year >= substituir_desde) & cand.notna()
        preenchidos[v] = int((usar & (c.index.year >= cfg.ano_inicio) & (c.index.year <= cfg.ano_fim)).sum())
        c.loc[usar, v] = cand[usar]
    c = c.drop(columns=["temp_media_comp_c"], errors="ignore").reset_index()
    inv = c["temp_max_c"] < c["temp_min_c"]  # pode surgir ao misturar estações no mesmo dia
    c.loc[inv, ["temp_max_c", "temp_min_c"]] = np.nan
    return c, preenchidos


# =============================================================================
# 2. Índices climáticos
# =============================================================================


def radiacao_extraterrestre_mm(dia_ano, lat_graus: float) -> np.ndarray:
    """Ra em mm/dia equivalentes (FAO-56, eqs. 21-25 e fator 0,408)."""
    j = np.asarray(dia_ano, dtype=float)
    phi = np.radians(lat_graus)
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2 * np.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta)
                                             + np.cos(phi) * np.cos(delta) * np.sin(ws))
    return 0.408 * ra


def eto_hargreaves(df: pd.DataFrame, cfg: Config) -> pd.Series:
    tmax, tmin = df["temp_max_c"], df["temp_min_c"]
    if cfg.tmed_hargreaves == "compensada" and "temp_media_comp_c" in df.columns:
        tmed = df["temp_media_comp_c"]
    else:
        tmed = (tmax + tmin) / 2
    ra = radiacao_extraterrestre_mm(df["dia_ano"], cfg.lat_graus)
    return 0.0023 * np.sqrt((tmax - tmin).clip(lower=0)) * (tmed + 17.8) * ra


def classificar_unep(ia: float):
    if pd.isna(ia):
        return np.nan
    for lim, nome in [(0.05, "Hiperárido"), (0.20, "Árido"), (0.50, "Semiárido"), (0.65, "Subúmido seco")]:
        if ia < lim:
            return nome
    return "Úmido"


def _agregar(df: pd.DataFrame, chaves: list[str], min_frac_p: float, min_frac: float,
             exigir_meses: bool = False) -> pd.DataFrame:
    """Agrega sem imputação. Somas (P, ETo): P só é válida se a fração de dias
    válidos >= min_frac_p; ETo é estimada como média diária válida x nº de dias
    (válida se >= min_frac). Médias exigem >= min_frac."""
    g = df.groupby(chaves)
    out = pd.DataFrame({"n_dias": g.size()})
    for v in ["temp_max_c", "temp_min_c", "temp_media_comp_c", "umidade_rel_pct"]:
        if v in df.columns:
            frac = g[v].count() / out["n_dias"]
            out[v] = g[v].mean().where(frac >= min_frac)
    frac_p = g["precipitacao_mm"].count() / out["n_dias"]
    out["precipitacao_mm"] = g["precipitacao_mm"].sum(min_count=1).where(frac_p >= min_frac_p)
    frac_e = g["eto_mm"].count() / out["n_dias"]
    out["eto_mm"] = (g["eto_mm"].mean() * out["n_dias"]).where(frac_e >= min_frac)
    out["frac_validos_p"] = frac_p
    out["frac_validos_eto"] = frac_e
    if exigir_meses:  # ano só vale se nenhum mês tiver falha grande de chuva
        m = df.groupby(chaves + ["mes"])["precipitacao_mm"].agg(lambda s: s.notna().mean())
        pior_mes = m.groupby(level=chaves).min()
        out["pior_mes_frac_p"] = pior_mes
        out.loc[pior_mes < 0.80, "precipitacao_mm"] = np.nan
    out["ia"] = out["precipitacao_mm"] / out["eto_mm"]
    return out.reset_index()


def indices_anuais(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    a = _agregar(df, ["ano"], cfg.completude_anual_min, cfg.completude_anual_min, exigir_meses=True)
    a = a[(a["ano"] >= cfg.ano_inicio) & (a["ano"] <= cfg.ano_fim)].reset_index(drop=True)
    a["classificacao"] = a["ia"].apply(classificar_unep)
    return a


def indices_mensais(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    m = _agregar(df, ["ano", "mes"], cfg.completude_mensal_min_p, cfg.completude_mensal_min)
    m["data_ref"] = pd.to_datetime(dict(year=m["ano"], month=m["mes"], day=15))
    return m.sort_values("data_ref").reset_index(drop=True)


# =============================================================================
# 3. Testes de tendência
# =============================================================================


def _p_bicaudal(z):
    return float(2 * stats.norm.sf(abs(z)))


def _mk_s_var(x: np.ndarray):
    n = len(x)
    s = sum(np.sign(x[k + 1:] - x[k]).sum() for k in range(n - 1))
    _, cont = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(cont * (cont - 1) * (2 * cont + 5))) / 18.0
    return float(s), float(var)


def _z(s, var):
    if var <= 0:
        return 0.0
    return (s - 1) / math.sqrt(var) if s > 0 else (s + 1) / math.sqrt(var) if s < 0 else 0.0


def mann_kendall(x) -> dict:
    """MK clássico + modificado de Hamed & Rao (1998) + Theil-Sen (scipy)."""
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x), dtype=float)
    ok = ~np.isnan(x)
    x, t = x[ok], t[ok]
    n = len(x)
    if n < 8:
        return {"n": n}
    s, var = _mk_s_var(x)
    z = _z(s, var)
    sen = stats.theilslopes(x, t, alpha=0.95)
    # Hamed & Rao: autocorrelação dos postos da série sem tendência
    resid = x - sen.slope * t
    r = stats.rankdata(resid)
    r = r - r.mean()
    acf = np.array([np.sum(r[:-k] * r[k:]) / np.sum(r * r) for k in range(1, n)])
    lim = stats.norm.ppf(0.975) / math.sqrt(n)
    soma = sum((n - k) * (n - k - 1) * (n - k - 2) * acf[k - 1]
               for k in range(1, n) if abs(acf[k - 1]) > lim)
    fator = 1 + 2 / (n * (n - 1) * (n - 2)) * soma
    z_hr = _z(s, var * max(fator, 1e-6))
    return {
        "n": n, "S": s, "z": z, "p": _p_bicaudal(z),
        "p_hamed_rao": _p_bicaudal(z_hr), "fator_hr": float(fator),
        "sen": float(sen.slope), "sen_ic_min": float(sen.low_slope), "sen_ic_max": float(sen.high_slope),
        "sen_intercepto": float(sen.intercept),
    }


def mann_kendall_sazonal(m: pd.DataFrame, coluna: str) -> dict:
    s_tot, v_tot = 0.0, 0.0
    for mes in range(1, 13):
        x = m.loc[m["mes"] == mes].sort_values("ano")[coluna].dropna().to_numpy()
        if len(x) >= 4:
            s, v = _mk_s_var(x)
            s_tot += s
            v_tot += v
    z = _z(s_tot, v_tot)
    return {"S": s_tot, "z": z, "p": _p_bicaudal(z)}


def pettitt(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    sgn = np.sign(x[:, None] - x[None, :])
    U = np.array([sgn[: t + 1, t + 1:].sum() for t in range(n - 1)])
    k = int(np.argmax(np.abs(U)))
    K = float(abs(U[k]))
    p = min(1.0, 2 * math.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))
    return {"indice": k, "K": K, "p": p}


VARS_TENDENCIA = ["precipitacao_mm", "temp_max_c", "temp_min_c", "temp_media", "eto_mm", "ia"]


def analisar_tendencias(anual: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for v in VARS_TENDENCIA:
        if v not in anual.columns:
            continue
        val = anual.dropna(subset=[v]).reset_index(drop=True)
        anos = val["ano"].to_numpy()
        mk = mann_kendall(val[v].to_numpy())
        if mk.get("n", 0) < 8:
            continue
        # MK usa a posição na série; para anos com lacunas, recalcula Sen no eixo do ano
        sen = stats.theilslopes(val[v].to_numpy(), anos, alpha=0.95)
        mk.update(sen=float(sen.slope), sen_ic_min=float(sen.low_slope),
                  sen_ic_max=float(sen.high_slope), sen_intercepto=float(sen.intercept))
        pt = pettitt(val[v].to_numpy())
        # Pettitt: o índice k marca o ÚLTIMO ano antes da mudança; reportamos o
        # primeiro ano do novo regime (k+1), convenção mais comum na literatura.
        linhas.append({"variavel": v, **mk,
                       "ultimo_ano": int(anos[-1]), "ultimo_valor": float(val[v].iloc[-1]),
                       "pettitt_ano_ultimo_antes": int(anos[pt["indice"]]),
                       "pettitt_ano_mudanca": int(anos[min(pt["indice"] + 1, len(anos) - 1)]),
                       "pettitt_p": pt["p"]})
    return pd.DataFrame(linhas)


def projetar_ia(tend: pd.DataFrame, anual: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Projeção ilustrativa do IA. v4: reta de Theil-Sen (y = a + b*ano), com
    banda dada pelo IC95% da inclinação girando em torno do ponto mediano
    (ano mediano, IA mediano). v3: ancorada no último valor observado."""
    lin = tend.set_index("variavel").loc["ia"]
    b, bmin, bmax = lin["sen"], lin["sen_ic_min"], lin["sen_ic_max"]
    val = anual.dropna(subset=["ia"])
    if cfg.ancora_projecao == "ultimo_valor":
        x0, y0 = lin["ultimo_ano"], lin["ultimo_valor"]
    else:
        x0, y0 = float(np.median(val["ano"])), float(np.median(val["ia"]))
    linhas = []
    for ano in (int(lin["ultimo_ano"]),) + tuple(cfg.anos_projecao):
        d = ano - x0
        v = [y0 + b * d, y0 + bmin * d, y0 + bmax * d]
        linhas.append({"ano": ano, "ia": v[0], "ic_min": min(v[1:]), "ic_max": max(v[1:]),
                       "classe": classificar_unep(v[0])})
    return pd.DataFrame(linhas)


# =============================================================================
# 4. Padrões climáticos (mantidos da v3)
# =============================================================================


def clusters_e_qualidade(anual: pd.DataFrame, cfg: Config, k: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    cols = ["precipitacao_mm", "temp_max_c", "temp_min_c", "umidade_rel_pct", "eto_mm"]
    base = anual.dropna(subset=cols)
    rot = KMeans(n_clusters=k, n_init=10, random_state=cfg.random_state).fit_predict(
        StandardScaler().fit_transform(base[cols]))
    anual = anual.copy()
    anual.loc[base.index, "cluster"] = rot
    # renumera clusters por precipitação média decrescente (rótulos estáveis)
    ordem = anual.groupby("cluster")["precipitacao_mm"].mean().sort_values(ascending=False).index
    anual["cluster"] = anual["cluster"].map({c: i for i, c in enumerate(ordem)})
    centroides = anual.groupby("cluster")[cols].mean().reset_index()
    centroides["n_anos"] = anual.groupby("cluster").size().values
    p = anual["precipitacao_mm"]
    mu, sd = p.mean(), p.std()
    anual["qualidade"] = np.where(p > mu + 0.5 * sd, "Bom", np.where(p < mu - 0.5 * sd, "Ruim", "Moderado"))
    anual.loc[p.isna(), "qualidade"] = np.nan
    return anual, centroides


# =============================================================================
# 5. Vegetação (CSV exportado do GEE em composições de 16 dias)
# =============================================================================


def carregar_vegetacao(caminho: str) -> pd.DataFrame:
    v = pd.read_csv(caminho)
    v.columns = [c.strip().lower() for c in v.columns]
    v["data"] = pd.to_datetime(v["data"])
    v = v.dropna(subset=["ndvi"]).sort_values("data")
    v["ano"], v["mes"] = v["data"].dt.year, v["data"].dt.month
    return v


def vegetacao_mensal(v: pd.DataFrame) -> pd.DataFrame:
    return v.groupby(["ano", "mes"]).agg(ndvi=("ndvi", "mean"), evi=("evi", "mean"),
                                        savi=("savi", "mean")).reset_index()


# =============================================================================
# 6. Modelagem
# =============================================================================


def _metricas(y, p) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def _modelos_e_grades(cfg: Config):
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    return {
        "RF": (lambda **kw: RandomForestRegressor(n_estimators=300, random_state=cfg.random_state, n_jobs=-1, **kw),
               [{"max_depth": d, "min_samples_leaf": l} for d in (None, 8) for l in (1, 5)]),
        "XGBoost": (lambda **kw: XGBRegressor(n_estimators=400, subsample=0.8, colsample_bytree=0.8,
                                              random_state=cfg.random_state, n_jobs=4, **kw),
                    [{"max_depth": d, "learning_rate": lr} for d in (3, 5) for lr in (0.03, 0.1)]),
    }


def ajustar_e_avaliar(df: pd.DataFrame, features: list[str], alvo: str, baselines: dict,
                      cfg: Config, gap: int) -> dict:
    """Split cronológico; busca de hiperparâmetros por TimeSeriesSplit (com gap)
    somente no treino; avaliação no teste contra baselines; importância por
    permutação no teste."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import TimeSeriesSplit

    df = df.dropna(subset=features + [alvo]).reset_index(drop=True)
    n_teste = int(round(len(df) * cfg.frac_teste))
    tr, te = df.iloc[:-n_teste], df.iloc[-n_teste:]
    Xtr, ytr, Xte, yte = tr[features], tr[alvo], te[features], te[alvo]
    tscv = TimeSeriesSplit(n_splits=cfg.n_splits_cv, gap=gap)
    res = {"n_treino": len(tr), "n_teste": len(te),
           "periodo_treino": [str(tr["data_ref"].iloc[0].date()), str(tr["data_ref"].iloc[-1].date())],
           "periodo_teste": [str(te["data_ref"].iloc[0].date()), str(te["data_ref"].iloc[-1].date())],
           "features": features, "modelos": {}, "baselines": {}}
    for nome, fn in baselines.items():
        p = fn(tr, te)
        res["baselines"][nome] = {**_metricas(yte, p), "pred_teste": [float(x) for x in p]}
    for nome, (fab, grade) in _modelos_e_grades(cfg).items():
        melhor = None
        for params in grade:
            rmses = []
            for i_tr, i_va in tscv.split(Xtr):
                m = fab(**params).fit(Xtr.iloc[i_tr], ytr.iloc[i_tr])
                rmses.append(float(np.sqrt(np.mean((ytr.iloc[i_va] - m.predict(Xtr.iloc[i_va])) ** 2))))
            if melhor is None or np.mean(rmses) < melhor[1]:
                melhor = (params, float(np.mean(rmses)), float(np.std(rmses)))
        m = fab(**melhor[0]).fit(Xtr, ytr)
        p = m.predict(Xte)
        met = _metricas(yte, p)
        for b, mb in res["baselines"].items():
            met[f"skill_vs_{b}"] = 1 - (met["rmse"] ** 2) / (mb["rmse"] ** 2)
        pi = permutation_importance(m, Xte, yte, n_repeats=cfg.n_repeats_permutacao,
                                    random_state=cfg.random_state, scoring="neg_root_mean_squared_error")
        imp = sorted(zip(features, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])
        res["modelos"][nome] = {**met, "hiperparametros": {k: (None if v is None else v) for k, v in melhor[0].items()},
                                "cv_rmse": melhor[1], "cv_rmse_dp": melhor[2],
                                "importancia_permutacao": [{"feature": f, "media": float(a), "dp": float(s)} for f, a, s in imp],
                                "pred_teste": [float(x) for x in p]}
    res["y_teste"] = [float(x) for x in yte]
    res["datas_teste"] = [str(d.date()) for d in te["data_ref"]]
    return res


def dataset_e1(mensal: pd.DataFrame, veg_m: pd.DataFrame) -> tuple[pd.DataFrame, list, list]:
    """NDVI(t) explicado por clima ATÉ t-1. Retorna df, features só-clima e
    features clima+NDVI(t-1)."""
    d = mensal.merge(veg_m, on=["ano", "mes"], how="left").sort_values("data_ref").reset_index(drop=True)
    P = d["precipitacao_mm"]
    for w in (1, 3, 6):  # acumulado terminando em t-1
        d[f"p_acum_{w}m_l1"] = P.shift(1).rolling(w, min_periods=w).sum()
    base = ["temp_max_c", "temp_min_c", "umidade_rel_pct", "eto_mm", "ia"]
    for v in base:
        for k in (1, 2, 3):
            d[f"{v}_l{k}"] = d[v].shift(k)
    d["mes_sin"], d["mes_cos"] = np.sin(2 * np.pi * d["mes"] / 12), np.cos(2 * np.pi * d["mes"] / 12)
    d["ndvi_l1"] = d["ndvi"].shift(1)
    f_clima = [f"p_acum_{w}m_l1" for w in (1, 3, 6)] + [f"{v}_l{k}" for v in base for k in (1, 2, 3)] + ["mes_sin", "mes_cos"]
    return d, f_clima, f_clima + ["ndvi_l1"]


def _clim_mensal(tr, te, alvo):
    c = tr.groupby("mes")[alvo].mean()
    return te["mes"].map(c).fillna(tr[alvo].mean()).to_numpy()


def dataset_e2(diario: pd.DataFrame, h: int) -> tuple[pd.DataFrame, list]:
    d = diario.sort_values("data").reset_index(drop=True).copy()
    feats = []
    for w in (7, 14, 30):
        mp = int(0.8 * w)
        for v in ["temp_max_c", "temp_min_c", "umidade_rel_pct"]:
            d[f"{v}_m{w}"] = d[v].rolling(w, min_periods=mp).mean(); feats.append(f"{v}_m{w}")
        for v in ["precipitacao_mm", "eto_mm"]:
            d[f"{v}_s{w}"] = d[v].rolling(w, min_periods=mp).sum(); feats.append(f"{v}_s{w}")
    for k in (0, 1, 2):
        d[f"eto_l{k}"] = d["eto_mm"].shift(k); feats.append(f"eto_l{k}")
        d[f"tmax_l{k}"] = d["temp_max_c"].shift(k); feats.append(f"tmax_l{k}")
        d[f"tmin_l{k}"] = d["temp_min_c"].shift(k); feats.append(f"tmin_l{k}")
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * d["dia_ano"] / 365.25), np.cos(2 * np.pi * d["dia_ano"] / 365.25)
    feats += ["doy_sin", "doy_cos"]
    d["alvo"] = d["eto_mm"].shift(-h)
    d["dia_ano_alvo"] = (d["data"] + pd.Timedelta(days=h)).dt.day_of_year
    d["data_ref"] = d["data"]
    return d, feats


def _clim_doy(tr, te, janela=7):
    c = tr.groupby("dia_ano_alvo")["alvo"].mean().reindex(range(1, 367))
    ext = pd.concat([c.iloc[-janela:], c, c.iloc[:janela]])
    suav = ext.rolling(2 * janela + 1, center=True, min_periods=1).mean().iloc[janela:-janela]
    suav.index = range(1, 367)
    return te["dia_ano_alvo"].map(suav).fillna(tr["alvo"].mean()).to_numpy()


def spearman_e1(d: pd.DataFrame, feats: list) -> list:
    out = []
    for f in feats:
        s = d[["ndvi", f]].dropna()
        if len(s) > 10:
            r, p = stats.spearmanr(s["ndvi"], s[f])
            out.append({"feature": f, "rho": float(r), "p": float(p), "n": len(s)})
    return sorted(out, key=lambda t: -abs(t["rho"]))


# =============================================================================
# 7. Modo v3 (reprodução fiel do notebook v3, para verificação)
# =============================================================================


def _v3_preencher(df: pd.DataFrame, colunas: list[str], janela_anos: int = 10) -> pd.DataFrame:
    df = df.copy()
    meses, anos = df["data"].dt.month, df["data"].dt.year
    for col in colunas:
        falt = df[col].isna()
        if not falt.any():
            continue
        ok = ~falt
        mma = (df.loc[ok, [col]].assign(ano=anos[ok], mes=meses[ok]).groupby(["mes", "ano"])[col].mean())
        meses_disp = set(mma.index.get_level_values("mes"))
        for idx in df.index[falt]:
            m_alvo, a_alvo = meses.loc[idx], anos.loc[idx]
            if m_alvo not in meses_disp:
                continue
            cand = mma.loc[m_alvo]
            sel = sorted(cand.index, key=lambda a: (abs(a - a_alvo), a > a_alvo))[:janela_anos]
            df.loc[idx, col] = cand.loc[sel].mean()
    return df


def rodar_v3(caminho_inmet: str, cfg: Config) -> dict:
    """Reproduz Tabela 1, MK/Pettitt e projeção do notebook v3. Atenção: a v3 lia
    apenas as linhas presentes no arquivo (sem reindexar o calendário) e
    calculava a completude por datas presentes."""
    bruto = carregar_inmet(caminho_inmet)
    presentes = bruto[bruto["no_arquivo"]]
    df = presentes.drop(columns=["ano", "mes", "dia_ano", "no_arquivo"]).reset_index(drop=True)
    num = [c for c in df.columns if c != "data"]
    df = _v3_preencher(df, num)
    df["ano"], df["mes"], df["dia_ano"] = df["data"].dt.year, df["data"].dt.month, df["data"].dt.day_of_year
    df["eto_mm"] = eto_hargreaves(df, cfg)
    g = df.groupby("ano")
    anual = pd.DataFrame({"precipitacao_mm": g["precipitacao_mm"].sum(), "temp_max_c": g["temp_max_c"].mean(),
                          "temp_min_c": g["temp_min_c"].mean(), "temp_media": g["temp_media_comp_c"].mean(),
                          "umidade_rel_pct": g["umidade_rel_pct"].mean(), "eto_mm": g["eto_mm"].sum()})
    dias = g["data"].nunique()
    esp = pd.Series({a: 366 if pd.Timestamp(f"{a}-12-31").is_leap_year else 365 for a in dias.index})
    anual["completude"] = dias / esp
    anual = anual.reset_index()
    anual.loc[anual["completude"] < 0.9, anual.columns.difference(["ano", "completude"])] = np.nan
    anual["ia"] = anual["precipitacao_mm"] / anual["eto_mm"]
    anual = anual[(anual["ano"] >= cfg.ano_inicio) & (anual["ano"] <= cfg.ano_fim)].reset_index(drop=True)
    tend = analisar_tendencias(anual)
    # v3 usava a mediana das inclinações pareadas por POSIÇÃO e IC de Gilbert;
    # com série anual contínua, a inclinação de Theil-Sen é idêntica.
    proj = projetar_ia(tend, anual, cfg)
    return {"anual": anual, "tendencias": tend, "projecao": proj}


# =============================================================================
# 8. Saídas (JSON, LaTeX, figuras)
# =============================================================================


def _br(x, casas=2):
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return "---"
    s = f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "$-$") if s.startswith("-") else s


def _p_fmt(p):
    return "$<$0,001" if p < 0.001 else _br(p, 3)


ROTULOS = {"precipitacao_mm": "Precipitação (mm)", "temp_max_c": "Temp. máxima (°C)",
           "temp_min_c": "Temp. mínima (°C)", "temp_media": "Temp. média (°C)", "eto_mm": "ETo (mm)",
           "ia": "Índice de aridez"}


def _tabular(cabecalho: list[str], linhas: list[list[str]], alinhamento: str) -> str:
    out = [f"\\begin{{tabular}}{{{alinhamento}}}", "\\toprule", " & ".join(cabecalho) + " \\\\", "\\midrule"]
    out += [" & ".join(l) + " \\\\" for l in linhas]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def escrever_tabelas(r: dict, pasta: str):
    os.makedirs(pasta, exist_ok=True)
    w = lambda nome, txt: open(os.path.join(pasta, nome), "w", encoding="utf-8").write(txt.replace("°C", "$^\\circ$C").replace("R²", "R$^2$"))
    a = r["anual"]
    w("anual.tex", _tabular(
        ["Ano", "P (mm)", "Tmáx (°C)", "Tmín (°C)", "UR (\\%)", "ETo (mm)", "IA", "Classe UNEP"],
        [[str(int(x.ano)), _br(x.precipitacao_mm, 1), _br(x.temp_max_c), _br(x.temp_min_c),
          _br(x.umidade_rel_pct, 1), _br(x.eto_mm, 0), _br(x.ia, 3),
          x.classificacao if isinstance(x.classificacao, str) else "excluído (falhas)"] for x in a.itertuples()],
        "rrrrrrrl"))
    f = r["faltantes"]
    cols = [c for c in ["precipitacao_mm", "temp_max_c", "temp_min_c", "umidade_rel_pct"] if c in f.columns]
    fc = r["faltantes_conv"].set_index("ano") if "faltantes_conv" in r else None
    def _celula(x, c):  # com duas estações: "só convencional / série combinada"
        return _br(x[c], 1) if fc is None else f"{_br(fc.loc[x['ano'], c], 1)} / {_br(x[c], 1)}"
    w("faltantes.tex", _tabular(["Ano", "P", "Tmáx", "Tmín", "UR"][: len(cols) + 1],
                                [[str(int(x["ano"]))] + [_celula(x, c) for c in cols] for _, x in f.iterrows()],
                                "r" * (len(cols) + 1)))
    if "concordancia" in r:
        w("concordancia.tex", _tabular(["Variável", "Escala", "$n$", "Viés (A321 $-$ 82791)", "EAM", "$r$"],
            [[ROTULOS.get(x.variavel, "Umidade relativa (\\%)"), x.escala, str(x.n), _br(x.vies), _br(x.mae), _br(x.r)]
             for x in r["concordancia"].itertuples()], "llrrrr"))
        w("divergencia_anual.tex", _tabular(["Ano", "$\\Delta$Tmáx (°C)", "$\\Delta$Tmín (°C)", "$\\Delta$UR (p.p.)", "Dias (Tmín)"],
            [[str(int(x.ano)), _br(x.temp_max_c), _br(x.temp_min_c), _br(x.umidade_rel_pct, 1), str(int(x.dias_tmin))]
             for x in r["divergencia_anual"].itertuples()], "rrrrr"))
    if "estacoes" in r:
        w("estacoes.tex", _tabular(["Resultado", "Só convencional (82791)", "Com preenchimento (A321)"],
            [[x["resultado"], x["conv"], x["comb"]] for x in r["estacoes"].to_dict("records")], "lrr"))
    t = r["tendencias"]
    w("tendencias.tex", _tabular(
        ["Variável", "$n$", "$p$ MK", "$p$ MK-HR", "Sen (unid./ano)", "IC95\\% Sen", "Pettitt (último ano antes)", "$p$ Pettitt"],
        [[ROTULOS.get(x.variavel, x.variavel), str(int(x.n)), _p_fmt(x.p), _p_fmt(x.p_hamed_rao),
          _br(x.sen, 4 if x.variavel == "ia" else 3), f"[{_br(x.sen_ic_min, 4 if x.variavel == 'ia' else 3)}; {_br(x.sen_ic_max, 4 if x.variavel == 'ia' else 3)}]",
          str(x.pettitt_ano_ultimo_antes), _p_fmt(x.pettitt_p)] for x in t.itertuples()], "lrrrrlrr"))
    pj = r["projecao"] if r.get("projecao") is not None else pd.DataFrame(columns=["ano", "ia", "ic_min", "ic_max", "classe"])
    def _classes_ic(x):  # classes UNEP cobertas pelo IC95%; se forem várias, não há classe definida
        a, b = classificar_unep(max(x.ic_min, 0.0)), classificar_unep(x.ic_max)
        return str(x.classe) if a == b else f"indefinida ({a} a {b})"
    w("projecao.tex", _tabular(["Ano", "IA (reta de Sen)", "IC95\\%", "Classe UNEP compatível com o IC95\\%"],
                               [[str(x.ano), _br(x.ia, 3), f"[{_br(x.ic_min, 3)}; {_br(x.ic_max, 3)}]", _classes_ic(x)]
                                for x in pj.itertuples()], "rrll"))
    c = r.get("centroides", pd.DataFrame(columns=["cluster", "n_anos", "precipitacao_mm", "temp_max_c", "temp_min_c", "umidade_rel_pct", "eto_mm"]))
    w("clusters.tex", _tabular(["Grupo", "Anos", "P (mm)", "Tmáx (°C)", "Tmín (°C)", "UR (\\%)", "ETo (mm)"],
                               [[str(int(x.cluster)), str(int(x.n_anos)), _br(x.precipitacao_mm, 1), _br(x.temp_max_c),
                                 _br(x.temp_min_c), _br(x.umidade_rel_pct, 1), _br(x.eto_mm, 0)] for x in c.itertuples()],
                               "rrrrrrr"))
    if "comparacao" in r:
        w("comparacao.tex", _tabular(
            ["Configuração", "Anos (IA)", "$p$ IA", "Sen IA", "IA 2050", "$p$ ETo", "Sen ETo", "$p$ Tmáx", "$p$ Tmín"],
            [[x.configuracao, str(x.anos_ia), _p_fmt(x.ia_p), _br(x.ia_sen, 4), _br(x.ia_2050, 3), _p_fmt(x.eto_p),
              _br(x.eto_sen, 2), _p_fmt(x.tmax_p), _p_fmt(x.tmin_p)] for x in r["comparacao"].itertuples()], "lrrrrrrrr"))
    if "dicionario" in r:
        w("dicionario.tex", _tabular(["Variável", "Descrição", "Unidade", "Fonte", "$n$", "Faltantes (\\%)", "Mín.", "Máx."],
            [[x.variavel.replace("_", "\\_"), x.descricao, x.unidade, x.fonte, str(x.n), _br(x.faltantes_pct, 1),
              _br(x.min, 2), _br(x.max, 2)] for x in r["dicionario"].itertuples()], "lllllrrr"))
    if "veg_anual" in r:
        w("veg_anual.tex", _tabular(["Ano", "NDVI", "EVI", "SAVI"],
                                    [[str(int(x.ano)), _br(x.ndvi, 3), _br(x.evi, 3), _br(x.savi, 3)]
                                     for x in r["veg_anual"].itertuples()], "rrrr"))
    for chave, nome in [("e1", "e1.tex"), ("e2", "e2.tex")]:
        if chave not in r:
            continue
        linhas = []
        for exp, res in r[chave].items():
            bl = list(res["baselines"].keys())
            for b, mb in res["baselines"].items():
                linhas.append([exp, f"Baseline: {b}", _br(mb["rmse"], 3), _br(mb["mae"], 3), _br(mb["r2"], 3)] + ["---"] * len(bl))
            for m, mm in res["modelos"].items():
                linhas.append([exp, m, _br(mm["rmse"], 3), _br(mm["mae"], 3), _br(mm["r2"], 3)]
                              + [_br(mm[f"skill_vs_{b}"], 3) for b in bl])
        bl = list(next(iter(r[chave].values()))["baselines"].keys())
        w(nome, _tabular(["Experimento", "Modelo", "RMSE", "MAE", "R²"] + [f"Skill vs {b}" for b in bl],
                         linhas, "ll" + "r" * (3 + len(bl))))
    if "e1" in r and "E1a (só clima)" in r["e1"]:
        res = r["e1"]["E1a (só clima)"]
        top = res["modelos"]["XGBoost"]["importancia_permutacao"][:8]
        top_rf = {d["feature"]: d for d in res["modelos"]["RF"]["importancia_permutacao"]}
        w("importancia_e1.tex", _tabular(["Variável", "RF", "XGBoost"],
                                         [[d["feature"].replace("_", "\\_"), _br(top_rf[d["feature"]]["media"], 4), _br(d["media"], 4)] for d in top],
                                         "lrr"))
        sp = r["spearman_e1"][:8]
        w("spearman_e1.tex", _tabular(["Variável", "$\\rho$", "$p$", "$n$"],
                                      [[d["feature"].replace("_", "\\_"), _br(d["rho"], 3), _p_fmt(d["p"]), str(d["n"])] for d in sp], "lrrr"))


def _quebrar(datas, y):
    """Insere NaN nas lacunas da série para o gráfico não ligar pontos distantes."""
    datas = pd.DatetimeIndex(datas); y = np.asarray(y, dtype=float)
    passo = np.median(np.diff(datas.asi8)) if len(datas) > 1 else 0
    xs, ys = [], []
    for i in range(len(datas)):
        if i and datas.asi8[i] - datas.asi8[i - 1] > 1.5 * passo:
            xs.append(datas[i - 1] + (datas[i] - datas[i - 1]) / 2); ys.append(np.nan)
        xs.append(datas[i]); ys.append(y[i])
    return xs, ys


def figuras(r: dict, pasta: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(pasta, exist_ok=True)
    a, t = r["anual"], r["tendencias"].set_index("variavel")
    fig, axs = plt.subplots(3, 2, figsize=(11, 9))
    for ax, v in zip(axs.ravel(), VARS_TENDENCIA):
        if v not in t.index:
            ax.axis("off"); continue
        ax.plot(a["ano"], a[v], "o-", ms=3)
        x = a["ano"].to_numpy(dtype=float)
        ax.plot(x, t.loc[v, "sen_intercepto"] + t.loc[v, "sen"] * x, "--", color="C3",
                label=f"Sen {t.loc[v,'sen']:+.3g}/ano (p={t.loc[v,'p']:.3f})")
        ax.set_title(ROTULOS[v], fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "tendencias.png"), dpi=200); plt.close(fig)
    for chave in ("e1", "e2"):
        if chave not in r:
            continue
        exps = list(r[chave].items())
        fig, axs = plt.subplots(len(exps), 1, figsize=(11, 3.2 * len(exps)), squeeze=False)
        for ax, (exp, res) in zip(axs[:, 0], exps):
            d = pd.to_datetime(res["datas_teste"])
            ax.plot(*_quebrar(d, res["y_teste"]), color="k", lw=1, label="Observado")
            for m, mm in res["modelos"].items():
                ax.plot(*_quebrar(d, mm["pred_teste"]), lw=1, label=f"{m} (R²={mm['r2']:.2f})")
            ax.set_title(exp, fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(pasta, f"{chave}_teste.png"), dpi=200); plt.close(fig)


def _json(o):
    if isinstance(o, pd.DataFrame):
        return json.loads(o.to_json(orient="records", force_ascii=False))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


# =============================================================================
# 9. Orquestração
# =============================================================================


def nucleo_climatico(diario: pd.DataFrame, cfg: Config) -> dict:
    """Anual + tendências + projeção para uma configuração (sem imputação)."""
    d = diario.copy()
    d["eto_mm"] = eto_hargreaves(d, cfg)
    anual = indices_anuais(d, cfg)
    anual["temp_media"] = (anual["temp_media_comp_c"] if "temp_media_comp_c" in anual.columns
                           else (anual["temp_max_c"] + anual["temp_min_c"]) / 2)
    tend = analisar_tendencias(anual)
    proj = projetar_ia(tend, anual, cfg) if "ia" in set(tend.get("variavel", [])) else None
    return {"anual": anual, "tendencias": tend, "projecao": proj}


def _linha_comparacao(nome, anual, tend, proj):
    t = tend.set_index("variavel") if len(tend) else pd.DataFrame()
    g = lambda v, c: float(t.loc[v, c]) if v in t.index else float("nan")
    p50 = float(proj.set_index("ano").loc[2050, "ia"]) if proj is not None and 2050 in set(proj["ano"]) else float("nan")
    return {"configuracao": nome, "anos_ia": int(anual["ia"].notna().sum()),
            "ia_p": g("ia", "p"), "ia_sen": g("ia", "sen"), "eto_p": g("eto_mm", "p"), "eto_sen": g("eto_mm", "sen"),
            "tmax_p": g("temp_max_c", "p"), "tmin_p": g("temp_min_c", "p"), "ia_2050": p50}


def comparacao_v3_v4(caminho_inmet: str, diario: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Ablação: aplica as mudanças da v4 uma a uma sobre a v3."""
    base = asdict(cfg)
    v3 = rodar_v3(caminho_inmet, Config(**{**base, "modo": "v3"}))
    linhas = [_linha_comparacao("Com preenchimento, 2000--2025", v3["anual"], v3["tendencias"], v3["projecao"])]
    # Separa os dois efeitos da primeira mudança: método v3 (com imputação) restrito
    # aos mesmos anos/variáveis que a v4 considera válidos.
    ref = nucleo_climatico(diario, Config(**{**base, "tmed_hargreaves": "compensada",
                                             "ancora_projecao": "ultimo_valor"}))["anual"].set_index("ano")
    # Método v3 sem os anos 2020-2025 (isola o efeito do período recente)
    a19 = v3["anual"].copy()
    a19.loc[a19["ano"] > 2019, VARS_TENDENCIA] = np.nan
    t19 = analisar_tendencias(a19)
    linhas.append(_linha_comparacao("Com preenchimento, até 2019", a19, t19,
                                    projetar_ia(t19, a19, Config(**{**base, "modo": "v3", "ancora_projecao": "ultimo_valor"}))))
    a3 = v3["anual"].set_index("ano").copy()
    for c in VARS_TENDENCIA:
        if c in a3.columns and c in ref.columns:
            a3.loc[ref.reindex(a3.index)[c].isna(), c] = np.nan
    a3 = a3.reset_index()
    t3 = analisar_tendencias(a3)
    linhas.append(_linha_comparacao("Com preenchimento, só anos válidos", a3, t3,
                                    projetar_ia(t3, a3, Config(**{**base, "modo": "v3", "ancora_projecao": "ultimo_valor"}))))
    passos = [("+ sem preenchimento", dict(tmed_hargreaves="compensada", ancora_projecao="ultimo_valor")),
              ("+ Tmed do FAO-56", dict(tmed_hargreaves="tmax_tmin", ancora_projecao="ultimo_valor")),
              ("+ projeção pela reta de Sen (adotada)", dict(tmed_hargreaves="tmax_tmin", ancora_projecao="reta_sen")),
              ("Só convencional, completude mínima 95\\%", dict(completude_anual_min=0.95))]
    for nome, mud in passos:
        c = Config(**{**base, **mud})
        c.tmed_hargreaves = mud.get("tmed_hargreaves", cfg.tmed_hargreaves)
        c.ancora_projecao = mud.get("ancora_projecao", cfg.ancora_projecao)
        n = nucleo_climatico(diario, c)
        linhas.append(_linha_comparacao(nome, n["anual"], n["tendencias"], n["projecao"]))
    return pd.DataFrame(linhas)


UNIDADES = {"precipitacao_mm": ("Precipitação diária", "mm", "INMET 82791"),
            "temp_max_c": ("Temperatura máxima diária", "°C", "INMET 82791"),
            "temp_min_c": ("Temperatura mínima diária", "°C", "INMET 82791"),
            "temp_media_comp_c": ("Temperatura média compensada", "°C", "INMET 82791"),
            "umidade_rel_pct": ("Umidade relativa média diária", "\\%", "INMET 82791"),
            "eto_mm": ("ETo (Hargreaves-Samani)", "mm/dia", "calculada"),
            "ndvi": ("NDVI (composição de 16 dias)", "---", "MOD13Q1 v6.1"),
            "evi": ("EVI (composição de 16 dias)", "---", "MOD13Q1 v6.1"),
            "savi": ("SAVI, $L=0{,}5$ (composição de 16 dias)", "---", "MOD13Q1 v6.1")}


def dicionario_dados(diario: pd.DataFrame, veg: pd.DataFrame | None, cfg: Config,
                     combinada: bool = False) -> pd.DataFrame:
    d = diario[(diario["ano"] >= cfg.ano_inicio) & (diario["ano"] <= cfg.ano_fim)]
    linhas = []
    for v, (desc, un, fonte) in UNIDADES.items():
        src = d if v in d.columns else (veg if veg is not None and v in veg.columns else None)
        if src is None:
            continue
        s = src[v]
        if combinada and v in VARS_AUTO:
            fonte = "INMET 82791 + A321"
        linhas.append({"variavel": v, "descricao": desc, "unidade": un, "fonte": fonte,
                       "n": int(s.notna().sum()), "faltantes_pct": float(s.isna().mean() * 100),
                       "min": float(s.min()), "max": float(s.max())})
    return pd.DataFrame(linhas)


def comparar_estacoes(conv: dict, comb: dict) -> pd.DataFrame:
    """Mesmos resultados com e sem o preenchimento pela A321."""
    def resumo(r):
        t = r["tendencias"].set_index("variavel")
        out = {"Anos válidos (IA)": str(int(r["anual"]["ia"].notna().sum())),
               "Anos válidos (ETo)": str(int(r["anual"]["eto_mm"].notna().sum()))}
        for v, nome in [("precipitacao_mm", "P"), ("temp_max_c", "Tmáx"), ("temp_min_c", "Tmín"),
                        ("eto_mm", "ETo"), ("ia", "IA")]:
            out[f"$p$ Mann-Kendall, {nome}"] = _p_fmt(t.loc[v, "p"]) if v in t.index else "---"
        out["$p$ MK sazonal, IA"] = _p_fmt(r["mk_sazonal_ia"]["p"])
        for chave in ("e1", "e2"):
            for exp, res in r.get(chave, {}).items():
                ini, fim = res["periodo_teste"]
                out[f"{exp}: teste"] = f"{ini[:7]} a {fim[:7]}"
                for m, mm in res["modelos"].items():
                    out[f"{exp}: skill {m} vs climatologia"] = _br(mm["skill_vs_climatologia"], 3)
        return out
    a, b = resumo(conv), resumo(comb)
    # Os períodos de teste diferem; repete o skill só nas datas presentes nos dois.
    for chave in ("e1", "e2"):
        for exp, res_b in comb.get(chave, {}).items():
            res_a = conv.get(chave, {}).get(exp)
            if not res_a:
                continue
            datas = sorted(set(res_a["datas_teste"]) & set(res_b["datas_teste"]))
            if not datas:
                continue
            for saida, res in ((a, res_a), (b, res_b)):
                serie = lambda x: pd.Series(x, index=res["datas_teste"])[datas]
                y = serie(res["y_teste"])
                mse_clim = ((serie(res["baselines"]["climatologia"]["pred_teste"]) - y) ** 2).mean()
                saida[f"{exp}: testes em comum"] = str(len(datas))
                for m, mm in res["modelos"].items():
                    mse = ((serie(mm["pred_teste"]) - y) ** 2).mean()
                    saida[f"{exp}: skill {m} nos testes em comum"] = _br(1 - mse / mse_clim, 3)
    return pd.DataFrame([{"resultado": k, "conv": a.get(k, "---"), "comb": v} for k, v in b.items()])


def rodar(caminho_inmet: str, caminho_veg: str | None, cfg: Config, pasta_saida: str,
          caminho_auto: str | None = None) -> dict:
    if cfg.modo == "v3":
        r = rodar_v3(caminho_inmet, cfg)
        os.makedirs(pasta_saida, exist_ok=True)
        json.dump({"config": asdict(cfg), **r}, open(os.path.join(pasta_saida, "v3_compat.json"), "w"),
                  default=_json, ensure_ascii=False, indent=1)
        return r

    diario, qc = controle_plausibilidade(carregar_inmet(caminho_inmet))
    print("== controle de plausibilidade (valores anulados) ==", qc)
    no_periodo = lambda t: t[(t["ano"] >= cfg.ano_inicio) & (t["ano"] <= cfg.ano_fim)]
    conv = diario  # convencional pura: base da ablação v3 -> v4
    extra = {}
    if caminho_auto:
        auto, qc_auto = controle_plausibilidade(carregar_inmet(caminho_auto))
        print("== plausibilidade A321 (valores anulados) ==", qc_auto)
        resumo, divergencia = concordancia(no_periodo(conv), no_periodo(auto))
        diario, preenchidos = preencher_com_automatica(conv, auto, cfg)
        print("== dias preenchidos pela A321 ==", preenchidos)
        extra = {"concordancia": resumo, "divergencia_anual": divergencia, "dias_preenchidos": preenchidos,
                 "plausibilidade_auto": qc_auto, "faltantes_conv": no_periodo(tabela_faltantes(conv))}
    diario["eto_mm"] = eto_hargreaves(diario, cfg)
    r = {"faltantes": no_periodo(tabela_faltantes(diario)), "plausibilidade": qc, **extra}
    print("== % de dias sem dado válido, por ano ==")
    print(r["faltantes"].round(1).to_string(index=False))
    nc = nucleo_climatico(diario, cfg)
    anual, tend = nc["anual"], nc["tendencias"]
    excl = anual.loc[anual["ia"].isna(), "ano"].tolist()
    print(f"\nAnos excluídos do IA (completude): {excl or 'nenhum'} -> {anual['ia'].notna().sum()} anos válidos")
    mensal = indices_mensais(diario, cfg)
    mensal = no_periodo(mensal).reset_index(drop=True)
    r.update(anual=anual, tendencias=tend, projecao=nc["projecao"], mk_sazonal_ia=mann_kendall_sazonal(mensal, "ia"))
    if r["projecao"] is None:
        print("[aviso] IA com menos de 8 anos válidos: projeção não calculada.")
    if anual.dropna(subset=["precipitacao_mm", "temp_max_c", "temp_min_c", "umidade_rel_pct", "eto_mm"]).shape[0] >= 6:
        r["anual"], r["centroides"] = clusters_e_qualidade(anual, cfg)
    else:
        print("[aviso] menos de 6 anos completos: agrupamento K-means não executado.")
    r["comparacao"] = comparacao_v3_v4(caminho_inmet, conv, cfg)
    if caminho_auto:
        c = r["comparacao"]
        c["configuracao"] = c["configuracao"].str.replace(" (adotada)", "", regex=False)
        linhas = []
        for nome, args in [("+ A321 sem correção de viés", dict(corrigir_vies=False)),
                           ("+ A321 substitui Tmín/UR desde 2023", dict(substituir_desde=2023)),
                           ("+ preenchimento pela A321 (adotada)", {})]:
            n = nucleo_climatico(preencher_com_automatica(conv, auto, cfg, **args)[0], cfg)
            linhas.append(_linha_comparacao(nome, n["anual"], n["tendencias"], n["projecao"]))
        n = nucleo_climatico(diario, Config(**{**asdict(cfg), "completude_anual_min": 0.95}))
        linhas.append(_linha_comparacao("Com A321, completude mínima 95\\%", n["anual"], n["tendencias"], n["projecao"]))
        r["comparacao"] = pd.concat([c, pd.DataFrame(linhas)], ignore_index=True)
    # sensibilidade: ETo com Tmed compensada (só existe na estação convencional)
    if "temp_media_comp_c" in conv.columns:
        alt = conv.copy(); cfg_alt = Config(**{**asdict(cfg), "tmed_hargreaves": "compensada"})
        alt["eto_mm"] = eto_hargreaves(alt, cfg_alt)
        a_alt = indices_anuais(alt, cfg)
        base = conv.copy(); base["eto_mm"] = eto_hargreaves(base, cfg)
        r["sensibilidade_tmed"] = {"eto_media_anual_tmaxtmin": float(indices_anuais(base, cfg)["eto_mm"].mean()),
                                   "eto_media_anual_compensada": float(a_alt["eto_mm"].mean()),
                                   "tendencia_eto_compensada": mann_kendall(a_alt["eto_mm"].to_numpy())}
    # E1 — vegetação
    if caminho_veg:
        veg = vegetacao_mensal(carregar_vegetacao(caminho_veg))
        d1, f_clima, f_mix = dataset_e1(mensal, veg)
        bl = {"climatologia": lambda tr, te: _clim_mensal(tr, te, "ndvi"),
              "persistência": lambda tr, te: te["ndvi_l1"].to_numpy()}
        dd = d1.dropna(subset=f_mix + ["ndvi"])  # mesmo conjunto de linhas nos dois cenários
        r["e1"] = {"E1a (só clima)": ajustar_e_avaliar(dd, f_clima, "ndvi", bl, cfg, gap=6),
                   "E1b (clima + NDVI t-1)": ajustar_e_avaliar(dd, f_mix, "ndvi", bl, cfg, gap=6)}
        r["spearman_e1"] = spearman_e1(d1, f_clima)
        r["veg_anual"] = veg.groupby("ano")[["ndvi", "evi", "savi"]].mean().reset_index()
        r["dicionario"] = dicionario_dados(diario, carregar_vegetacao(caminho_veg), cfg, bool(caminho_auto))
    else:
        r["dicionario"] = dicionario_dados(diario, None, cfg, bool(caminho_auto))
    # E2 — ETo diária
    r["e2"] = {}
    for h in cfg.horizontes_e2:
        d2, f2 = dataset_e2(diario[(diario["ano"] >= cfg.ano_inicio) & (diario["ano"] <= cfg.ano_fim)], h)
        bl = {"climatologia": _clim_doy, "persistência": lambda tr, te: te["eto_l0"].to_numpy()}
        r["e2"][f"E2 (h={h} dia{'s' if h > 1 else ''})"] = ajustar_e_avaliar(d2, f2, "alvo", bl, cfg, gap=30 + h)

    if caminho_auto:  # mesma análise sem a A321, para comparação
        print("\n######## só estação convencional (comparação) ########")
        so_conv = rodar(caminho_inmet, caminho_veg, cfg, os.path.join(pasta_saida, "so_convencional"))
        r["estacoes"] = comparar_estacoes(so_conv, r)
    os.makedirs(pasta_saida, exist_ok=True)
    json.dump({"config": asdict(cfg), **r}, open(os.path.join(pasta_saida, "v4.json"), "w", encoding="utf-8"),
              default=_json, ensure_ascii=False, indent=1)
    escrever_tabelas(r, os.path.join(pasta_saida, "tabelas"))
    figuras(r, os.path.join(pasta_saida, "figuras"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inmet", required=True)
    ap.add_argument("--inmet-auto", help="CSV do BDMEP da estação automática A321 (preenche falhas)")
    ap.add_argument("--veg")
    ap.add_argument("--out", default="saida")
    ap.add_argument("--modo", default="v4", choices=["v4", "v3"])
    a = ap.parse_args()
    r = rodar(a.inmet, a.veg, Config(modo=a.modo), a.out, a.inmet_auto)
    print(r["tendencias"][["variavel", "n", "p", "p_hamed_rao", "sen"]].to_string(index=False))
    print(f"\n-> resultados em {a.out}/")


if __name__ == "__main__":
    main()
