"""Extrai NDVI/EVI/SAVI (MODIS MOD13Q1) via Earth Engine — versão local da célula 2 do notebook_v4.

Uso:
    python extrair_vegetacao.py --projeto <id-do-projeto-gcp> [--geometria municipio_gaul|buffer_10km]
                                [--sem-mascara-urbana] [--saida ../../data/veg.csv]

Pré-requisito: `earthengine authenticate` (ou ee.Authenticate()) uma vez nesta máquina,
e um projeto do Google Cloud com a Earth Engine API habilitada.
"""
import argparse

import ee
import pandas as pd


def extrair(projeto: str, geometria: str, mascarar_urbano: bool) -> pd.DataFrame:
    ee.Initialize(project=projeto)

    if geometria == "municipio_gaul":
        fc = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(ee.Filter.And(
            ee.Filter.eq("ADM0_NAME", "Brazil"), ee.Filter.eq("ADM2_NAME", "Patos")))
        print("polígonos:", fc.size().getInfo(), "UF:", fc.aggregate_array("ADM1_NAME").getInfo())
        # garante o polígono de Patos-PB (contém a estação), caso exista homônimo em outra UF
        fc = fc.filterBounds(ee.Geometry.Point([-37.27388888, -7.05361111]))
        print("polígono escolhido:", fc.aggregate_array("ADM1_NAME").getInfo())
        geom = fc.geometry()
    else:
        geom = ee.Geometry.Point([-37.28083333, -7.05361111]).buffer(10000)
    print("área (km²):", round(geom.area(1).divide(1e6).getInfo(), 1))

    urbano = (ee.ImageCollection("MODIS/061/MCD12Q1").filterDate("2020-01-01", "2020-12-31")
              .first().select("LC_Type1").eq(13))

    def processar(img):
        ndvi = img.select("NDVI").multiply(0.0001).rename("NDVI")
        evi = img.select("EVI").multiply(0.0001).rename("EVI")
        red = img.select("sur_refl_b01").multiply(0.0001)
        nir = img.select("sur_refl_b02").multiply(0.0001)
        savi = nir.subtract(red).divide(nir.add(red).add(0.5)).multiply(1.5).rename("SAVI")
        m = img.select("SummaryQA").lte(1)
        if mascarar_urbano:
            m = m.And(urbano.Not())
        return ndvi.addBands(evi).addBands(savi).updateMask(m).copyProperties(img, ["system:time_start"])

    col = (ee.ImageCollection("MODIS/061/MOD13Q1").filterDate("2000-01-01", "2025-12-31")
           .filterBounds(geom).map(processar))

    def reduzir(img):
        s = img.reduceRegion(ee.Reducer.mean(), geom, 250, maxPixels=1e9)
        n = img.select("NDVI").reduceRegion(ee.Reducer.count(), geom, 250, maxPixels=1e9).get("NDVI")
        return ee.Feature(None, s).set("data", img.date().format("YYYY-MM-dd"), "n_pixels", n)

    feats = col.map(reduzir).getInfo()["features"]
    return pd.DataFrame([{"data": f["properties"]["data"], "ndvi": f["properties"].get("NDVI"),
                          "evi": f["properties"].get("EVI"), "savi": f["properties"].get("SAVI"),
                          "n_pixels": f["properties"].get("n_pixels")} for f in feats])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--projeto", required=True)
    ap.add_argument("--geometria", default="municipio_gaul", choices=["municipio_gaul", "buffer_10km"])
    ap.add_argument("--sem-mascara-urbana", action="store_true")
    ap.add_argument("--saida", default="../../data/veg_v4_municipio_gaul_semurbano.csv")
    a = ap.parse_args()
    veg = extrair(a.projeto, a.geometria, not a.sem_mascara_urbana)
    veg.to_csv(a.saida, index=False)
    print(len(veg), "composições ->", a.saida)
    print(veg.describe().round(3))
