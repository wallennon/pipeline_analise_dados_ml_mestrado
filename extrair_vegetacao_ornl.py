"""Extrai NDVI/EVI/SAVI (MODIS MOD13Q1 v6.1) para o município de Patos-PB, sem a
área urbana, pelo serviço público do ORNL DAAC (NASA), sem login.

Equivale ao extrair_vegetacao.py (Earth Engine), com duas diferenças: o limite
municipal vem da malha do IBGE (e não do FAO/GAUL 2015) e o recorte é feito
localmente, pelo centro de cada pixel.

Filtros:
  - confiabilidade do pixel (equivalente ao SummaryQA) <= 1: bom ou marginal;
  - área urbana mascarada pela classe 13 (IGBP) do MCD12Q1 de 2020.

Uso:
    python extrair_vegetacao_ornl.py [--saida ../../data/veg_municipio_semurbano.csv]
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from matplotlib.path import Path

API = "https://modis.ornl.gov/rst/api/v1"
IBGE = ("https://servicodados.ibge.gov.br/api/v3/malhas/municipios/2510808"
        "?formato=application/vnd.geo%2Bjson&qualidade=maxima")
R = 6371007.181  # raio da esfera da projeção sinusoidal MODIS (m)
INICIO, FIM = "2000-01-01", "2025-12-31"
BANDAS = {"ndvi": "250m_16_days_NDVI", "evi": "250m_16_days_EVI",
          "red": "250m_16_days_red_reflectance", "nir": "250m_16_days_NIR_reflectance",
          "qa": "250m_16_days_pixel_reliability"}


def baixar(url: str, **params) -> dict:
    for tentativa in range(6):
        try:
            r = requests.get(url, params=params, headers={"Accept": "application/json"}, timeout=180)
            if r.status_code == 200:
                return r.json()
            erro = f"HTTP {r.status_code}: {r.text[:200]}"
        except (requests.RequestException, ValueError) as e:
            erro = str(e)
        time.sleep(5 * (tentativa + 1))
    raise RuntimeError(f"falha em {url} {params}: {erro}")


def limite_municipal() -> tuple[list[np.ndarray], np.ndarray]:
    geo = baixar(IBGE)["features"][0]["geometry"]
    partes = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
    aneis = [np.asarray(anel, dtype=float) for parte in partes for anel in parte]
    return aneis, np.vstack(aneis)


def dentro(aneis, lon, lat) -> np.ndarray:
    pts = np.column_stack([lon.ravel(), lat.ravel()])
    m = np.zeros(len(pts), dtype=bool)
    for anel in aneis:  # regra par-ímpar (trata furos)
        m ^= Path(anel).contains_points(pts)
    return m.reshape(lon.shape)


def coordenadas(sub: dict) -> tuple[np.ndarray, np.ndarray]:
    """Longitude/latitude do centro de cada pixel de um recorte sinusoidal."""
    nl, nc, cs = sub["nrows"], sub["ncols"], sub["cellsize"]
    x = float(sub["xllcorner"]) + (np.arange(nc) + 0.5) * cs
    y = float(sub["yllcorner"]) + (nl - np.arange(nl) - 0.5) * cs
    X, Y = np.meshgrid(x, y)
    lat = Y / R
    return np.degrees(X / (R * np.cos(lat))), np.degrees(lat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="../../data/veg_municipio_semurbano.csv")
    ap.add_argument("--cache", default="saida/cache_ornl")
    ap.add_argument("--sem-mascara-urbana", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)

    aneis, todos = limite_municipal()
    (lon0, lat0), (lon1, lat1) = todos.min(0), todos.max(0)
    latc, lonc = round((lat0 + lat1) / 2, 5), round((lon0 + lon1) / 2, 5)
    km_ab = math.ceil((lat1 - lat0) / 2 * 111.2) + 1
    km_lr = math.ceil((lon1 - lon0) / 2 * 111.2 * math.cos(math.radians(latc))) + 1
    janela = dict(latitude=latc, longitude=lonc, kmAboveBelow=km_ab, kmLeftRight=km_lr)
    print(f"janela: centro ({latc}, {lonc}), ±{km_ab} km x ±{km_lr} km")

    datas = [d["modis_date"] for d in baixar(f"{API}/MOD13Q1/dates", latitude=latc, longitude=lonc)["dates"]
             if INICIO <= d["calendar_date"] <= FIM]
    blocos = [datas[i:i + 10] for i in range(0, len(datas), 10)]  # limite do serviço

    def bloco(tarefa):
        nome, i, b = tarefa
        arq = os.path.join(a.cache, f"{nome}_{b[0]}_{b[-1]}_{km_ab}x{km_lr}.json")
        if os.path.exists(arq):
            return nome, json.load(open(arq))
        r = baixar(f"{API}/MOD13Q1/subset", band=BANDAS[nome], startDate=b[0], endDate=b[-1], **janela)
        json.dump(r, open(arq, "w"))
        return nome, r

    tarefas = [(nome, i, b) for nome in BANDAS for i, b in enumerate(blocos)]
    valores, ref = {n: {} for n in BANDAS}, None
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, (nome, r) in enumerate(ex.map(bloco, tarefas), 1):
            ref = ref or r
            assert (r["nrows"], r["ncols"]) == (ref["nrows"], ref["ncols"])
            for s in r["subset"]:
                valores[nome][s["calendar_date"]] = np.asarray(s["data"], dtype=np.int32)
            if k % 25 == 0:
                print(f"  {k}/{len(tarefas)} blocos", flush=True)

    lon, lat = coordenadas(ref)
    mascara = dentro(aneis, lon, lat)
    area_total = mascara.sum() * ref["cellsize"] ** 2 / 1e6

    urb = baixar(f"{API}/MCD12Q1/dates", latitude=latc, longitude=lonc)["dates"]
    d2020 = [d["modis_date"] for d in urb if d["calendar_date"].startswith("2020")][0]
    u = baixar(f"{API}/MCD12Q1/subset", band="LC_Type1", startDate=d2020, endDate=d2020, **janela)
    ulon, ulat = coordenadas(u)
    classe = np.asarray(u["subset"][0]["data"], dtype=np.int32).reshape(ulat.shape)
    # vizinho mais próximo: para cada pixel de 250 m, o pixel de 500 m que o contém
    col = np.clip(((np.radians(lon) * np.cos(np.radians(lat)) * R - float(u["xllcorner"])) // u["cellsize"]).astype(int),
                  0, u["ncols"] - 1)
    lin = np.clip(u["nrows"] - 1 - ((np.radians(lat) * R - float(u["yllcorner"])) // u["cellsize"]).astype(int),
                  0, u["nrows"] - 1)
    urbano = classe[lin, col] == 13
    if not a.sem_mascara_urbana:
        mascara &= ~urbano
    mascara = mascara.ravel()
    print(f"área do município: {area_total:.1f} km2 | urbana mascarada: "
          f"{(urbano.ravel() & dentro(aneis, lon, lat).ravel()).sum() * ref['cellsize']**2 / 1e6:.1f} km2")

    linhas = []
    for data in sorted(valores["ndvi"]):
        v = {n: valores[n][data][mascara].astype(float) for n in BANDAS}
        ok = (v["qa"] >= 0) & (v["qa"] <= 1) & (v["ndvi"] > -2000) & (v["evi"] > -2000) \
             & (v["red"] >= 0) & (v["nir"] >= 0)
        if not ok.any():
            linhas.append({"data": data, "ndvi": None, "evi": None, "savi": None, "n_pixels": 0})
            continue
        red, nir = v["red"][ok] * 1e-4, v["nir"][ok] * 1e-4
        linhas.append({"data": data, "ndvi": v["ndvi"][ok].mean() * 1e-4, "evi": v["evi"][ok].mean() * 1e-4,
                       "savi": (1.5 * (nir - red) / (nir + red + 0.5)).mean(), "n_pixels": int(ok.sum())})
    veg = pd.DataFrame(linhas)
    veg.to_csv(a.saida, index=False)
    print(len(veg), "composições ->", a.saida, "| pixels no recorte:", int(mascara.sum()))
    print(veg.describe().round(4))


if __name__ == "__main__":
    main()
