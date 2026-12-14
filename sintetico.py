"""Gera dados SINTÉTICOS no layout do BDMEP/INMET e do CSV do GEE.

Servem só para testar que o pipeline roda de ponta a ponta. Nenhum número
gerado aqui pode ir para o documento.
"""
import numpy as np
import pandas as pd

CABECALHO_BDMEP = """Nome: PATOS
Codigo Estacao: 82791
Latitude: -7.05361111
Longitude: -37.28083333
Altitude: 249.09
Situacao: Operante
Data Inicial: 2000-01-01
Data Final: 2026-08-05
Periodicidade da Medicao: Diaria

Data Medicao;EVAPORACAO DO PICHE, DIARIA(mm);INSOLACAO TOTAL, DIARIO(h);PRECIPITACAO TOTAL, DIARIO(mm);TEMPERATURA MAXIMA, DIARIA(°C);TEMPERATURA MEDIA COMPENSADA, DIARIA(°C);TEMPERATURA MINIMA, DIARIA(°C);UMIDADE RELATIVA DO AR, MEDIA DIARIA(%);VENTO, VELOCIDADE MEDIA DIARIA (m/s);
"""


def gerar(caminho_inmet: str, caminho_veg: str, seed: int = 0, frac_falhas: float = 0.03):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2000-01-01", "2026-08-05", freq="D")
    doy = d.day_of_year.to_numpy()
    anos = (d.year - 2000).to_numpy()
    sazon_chuva = np.clip(np.cos(2 * np.pi * (doy - 80) / 365), 0, None) ** 2  # pico em março
    p_chuva = 0.05 + 0.45 * sazon_chuva
    ano_fator = rng.lognormal(0, 0.35, size=27)[anos]
    chuva = np.where(rng.random(len(d)) < p_chuva, rng.gamma(0.8, 12, len(d)) * ano_fator, 0.0)
    tmax = 33 + 2.5 * np.cos(2 * np.pi * (doy - 300) / 365) + 0.04 * anos + rng.normal(0, 1.0, len(d))
    tmin = 21 + 1.5 * np.cos(2 * np.pi * (doy - 40) / 365) + rng.normal(0, 0.8, len(d))
    tmed = (tmax + 2 * tmin) / 3 + 1.5
    ur = np.clip(60 + 20 * sazon_chuva + rng.normal(0, 5, len(d)), 20, 100)
    df = pd.DataFrame({"Data Medicao": d.strftime("%Y-%m-%d"), "evap": rng.gamma(4, 2, len(d)),
                       "ins": rng.uniform(5, 10, len(d)), "p": chuva, "tmax": tmax, "tmed": tmed,
                       "tmin": tmin, "ur": ur, "vento": rng.uniform(1, 4, len(d))})
    for c in ["p", "tmax", "tmed", "tmin", "ur"]:
        df.loc[rng.random(len(d)) < frac_falhas, c] = np.nan
    df.loc[(d >= "2023-03-01") & (d <= "2023-04-15"), ["p", "tmax", "tmin", "ur"]] = np.nan  # falha longa
    with open(caminho_inmet, "w", encoding="utf-8") as fh:
        fh.write(CABECALHO_BDMEP)
        for row in df.itertuples(index=False):
            vals = [row[0]] + ["null" if pd.isna(v) else f"{v:.1f}".replace(".", ",") for v in row[1:]]
            fh.write(";".join(vals) + ";\n")
    # vegetação: responde à chuva acumulada de ~3 meses
    s = pd.Series(chuva, index=d).rolling(90, min_periods=1).sum()
    comp = pd.date_range("2000-02-18", "2025-12-19", freq="16D")
    ndvi = 0.25 + 0.0012 * s.reindex(comp, method="nearest").to_numpy() + rng.normal(0, 0.03, len(comp))
    ndvi = np.clip(ndvi, 0.15, 0.85)
    pd.DataFrame({"data": comp.strftime("%Y-%m-%d"), "ndvi": ndvi, "evi": ndvi * 0.6 + rng.normal(0, .01, len(comp)),
                  "savi": ndvi * 0.62 + rng.normal(0, .01, len(comp))}).to_csv(caminho_veg, index=False)


if __name__ == "__main__":
    import sys
    gerar(sys.argv[1], sys.argv[2])
