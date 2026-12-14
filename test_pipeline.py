import numpy as np
import pandas as pd
import pytest
from scipy import stats

import pipeline as pl
import sintetico


def test_mk_s_bate_com_kendall_tau():
    rng = np.random.default_rng(1)
    x = rng.normal(size=30) + 0.05 * np.arange(30)
    mk = pl.mann_kendall(x)
    tau = stats.kendalltau(np.arange(30), x).statistic
    assert mk["S"] == pytest.approx(tau * 30 * 29 / 2)


def test_mk_detecta_tendencia_e_nao_inventa():
    rng = np.random.default_rng(2)
    assert pl.mann_kendall(np.arange(26) * 0.5 + rng.normal(size=26))["p"] < 0.01
    ps = [pl.mann_kendall(rng.normal(size=26))["p"] for _ in range(300)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09  # taxa de falso positivo ~5%


def test_sen_igual_theilslopes():
    rng = np.random.default_rng(3)
    x = rng.normal(size=26) + 0.1 * np.arange(26)
    assert pl.mann_kendall(x)["sen"] == pytest.approx(stats.theilslopes(x, np.arange(26)).slope)


def test_hamed_rao_infla_variancia_com_autocorrelacao():
    rng = np.random.default_rng(4)
    e = np.zeros(60)
    for i in range(1, 60):
        e[i] = 0.8 * e[i - 1] + rng.normal()
    mk = pl.mann_kendall(e)
    assert mk["fator_hr"] > 1 and mk["p_hamed_rao"] >= mk["p"]


def test_pettitt_localiza_degrau():
    x = np.r_[np.zeros(12), np.ones(14)] + np.random.default_rng(5).normal(0, 0.2, 26)
    pt = pl.pettitt(x)
    assert pt["indice"] == 11 and pt["p"] < 0.01


def test_eto_valor_plausivel_semiarido():
    df = pd.DataFrame({"temp_max_c": [34.0], "temp_min_c": [22.0], "dia_ano": [80]})
    eto = pl.eto_hargreaves(df, pl.Config())[0]
    assert 5 < eto < 7


@pytest.fixture(scope="module")
def dados(tmp_path_factory):
    d = tmp_path_factory.mktemp("sint")
    inm, veg = d / "inmet.csv", d / "veg.csv"
    sintetico.gerar(str(inm), str(veg))
    return str(inm), str(veg), d


def test_carga_detecta_falhas_e_nao_imputa(dados):
    df = pl.carregar_inmet(dados[0])
    assert {"precipitacao_mm", "temp_max_c", "temp_media_comp_c"} <= set(df.columns)
    falt = pl.tabela_faltantes(df).set_index("ano")
    assert falt.loc[2023, "precipitacao_mm"] > 10  # bloco de 46 dias sem dado
    assert df["precipitacao_mm"].isna().sum() > 0


def test_ano_com_mes_chuvoso_faltando_e_excluido(dados):
    df = pl.carregar_inmet(dados[0])
    df["eto_mm"] = pl.eto_hargreaves(df, pl.Config())
    a = pl.indices_anuais(df, pl.Config()).set_index("ano")
    assert np.isnan(a.loc[2023, "precipitacao_mm"]) and np.isnan(a.loc[2023, "ia"])
    assert a.loc[2010, "precipitacao_mm"] > 0


def test_features_e2_nao_olham_o_futuro(dados):
    df = pl.carregar_inmet(dados[0])
    df["eto_mm"] = pl.eto_hargreaves(df, pl.Config())
    d1, feats = pl.dataset_e2(df, h=1)
    df2 = df.copy()
    df2.loc[df2["data"] > "2010-06-01", ["temp_max_c", "temp_min_c", "umidade_rel_pct", "precipitacao_mm", "eto_mm"]] *= 3
    d2, _ = pl.dataset_e2(df2, h=1)
    i = d1.index[d1["data"] == "2010-06-01"][0]
    pd.testing.assert_series_equal(d1.loc[i, feats], d2.loc[i, feats])
    assert d1.loc[i, "alvo"] != d2.loc[i, "alvo"]  # o alvo (t+1) é que muda


def test_features_e1_so_usam_meses_anteriores(dados):
    df = pl.carregar_inmet(dados[0])
    df["eto_mm"] = pl.eto_hargreaves(df, pl.Config())
    m = pl.indices_mensais(df, pl.Config())
    veg = pl.vegetacao_mensal(pl.carregar_vegetacao(dados[1]))
    d, fc, fm = pl.dataset_e1(m, veg)
    i = d.index[(d["ano"] == 2010) & (d["mes"] == 6)][0]
    assert d.loc[i, "temp_max_c_l1"] == d.loc[i - 1, "temp_max_c"]
    assert d.loc[i, "p_acum_3m_l1"] == pytest.approx(d.loc[i - 3:i - 1, "precipitacao_mm"].sum())
    assert "ndvi" not in fc and "evi" not in fm and "savi" not in fm


def test_projecao_v4_ancora_na_reta(dados):
    tend = pd.DataFrame([{"variavel": "ia", "sen": -0.005, "sen_ic_min": -0.01, "sen_ic_max": 0.0,
                          "ultimo_ano": 2025, "ultimo_valor": 0.10}])
    anual = pd.DataFrame({"ano": range(2000, 2026), "ia": np.full(26, 0.40)})
    v4 = pl.projetar_ia(tend, anual, pl.Config()).set_index("ano")
    v3 = pl.projetar_ia(tend, anual, pl.Config(modo="v3")).set_index("ano")
    assert v4.loc[2050, "ia"] == pytest.approx(0.40 - 0.005 * 37.5)
    assert v3.loc[2050, "ia"] == pytest.approx(0.10 - 0.005 * 25)


def test_ponta_a_ponta_sintetico(dados):
    inm, veg, d = dados
    r = pl.rodar(inm, veg, pl.Config(n_repeats_permutacao=3), str(d / "saida"))
    for f in ["v4.json", "tabelas/anual.tex", "tabelas/tendencias.tex", "tabelas/e1.tex", "tabelas/e2.tex",
              "tabelas/faltantes.tex", "figuras/e1_teste.png"]:
        assert (d / "saida" / f).exists(), f
    e1 = r["e1"]["E1a (só clima)"]
    assert e1["n_teste"] > 40 and "persistência" in e1["baselines"]
    # dado sintético: NDVI depende da chuva acumulada -> clima deve bater a climatologia
    assert e1["modelos"]["RF"]["skill_vs_climatologia"] > 0
    r3 = pl.rodar(inm, None, pl.Config(modo="v3"), str(d / "saida3"))
    assert len(r3["anual"]) == 26


def _par_de_estacoes():
    datas = pd.date_range("2000-01-01", "2020-12-31")
    conv = pd.DataFrame({"data": datas, "precipitacao_mm": 1.0, "temp_max_c": 33.0, "temp_min_c": 21.0,
                         "temp_media_comp_c": 26.0, "umidade_rel_pct": 60.0})
    auto = conv.drop(columns="temp_media_comp_c").copy()
    auto["temp_min_c"] += 2.0  # viés conhecido
    auto["precipitacao_mm"] = 3.0
    auto.loc[auto["data"] < "2007-07-20", pl.VARS_AUTO] = np.nan
    conv.loc[conv["data"].isin(pd.to_datetime(["2005-03-01", "2019-03-01"])), pl.VARS_AUTO] = np.nan
    return conv, auto


def test_preenchimento_so_em_falhas_com_correcao_de_vies():
    conv, auto = _par_de_estacoes()
    d, n = pl.preencher_com_automatica(conv, auto, pl.Config())
    d = d.set_index("data")
    assert d.loc["2019-03-01", "temp_min_c"] == pytest.approx(21.0)   # 23 da automática - viés 2
    assert d.loc["2019-03-01", "precipitacao_mm"] == 3.0              # chuva sem correção
    assert np.isnan(d.loc["2005-03-01", "temp_min_c"])                # automática ainda não existia
    assert d.loc["2019-03-02", "precipitacao_mm"] == 1.0              # valor válido não é trocado
    assert n["temp_min_c"] == 1 and "temp_media_comp_c" not in d.columns


def test_substituicao_de_sensibilidade_so_troca_tmin_e_ur():
    conv, auto = _par_de_estacoes()
    auto.loc[auto["data"] >= "2020-01-01", "temp_min_c"] = 28.0
    d, _ = pl.preencher_com_automatica(conv, auto, pl.Config(), substituir_desde=2020)
    d = d.set_index("data")
    assert d.loc["2020-06-01", "temp_min_c"] == pytest.approx(26.0)
    assert d.loc["2020-06-01", "precipitacao_mm"] == 1.0


def test_ponta_a_ponta_com_duas_estacoes(dados):
    inm, veg, d = dados
    conv = pl.carregar_inmet(inm)
    auto = conv.loc[conv["data"] >= "2007-07-20", ["data"] + pl.VARS_AUTO].copy()
    auto = auto.fillna({"precipitacao_mm": 0.0, "temp_max_c": 33.0, "temp_min_c": 21.0, "umidade_rel_pct": 60.0})
    arq = d / "auto.csv"
    nomes = {"data": "Data Medicao", "precipitacao_mm": "PRECIPITACAO TOTAL, DIARIO (AUT)(mm)",
             "temp_max_c": "TEMPERATURA MAXIMA, DIARIA (AUT)(°C)", "temp_min_c": "TEMPERATURA MINIMA, DIARIA (AUT)(°C)",
             "umidade_rel_pct": "UMIDADE RELATIVA DO AR, MEDIA DIARIA (AUT)(%)"}
    with open(arq, "w", encoding="utf-8") as fh:
        fh.write(sintetico.CABECALHO_BDMEP.split("Data Medicao;")[0])
        auto.rename(columns=nomes).to_csv(fh, sep=";", decimal=",", index=False)
    r = pl.rodar(inm, veg, pl.Config(n_repeats_permutacao=3), str(d / "saida2"), str(arq))
    assert r["dias_preenchidos"]["temp_min_c"] > 0
    for f in ["estacoes", "concordancia", "divergencia_anual", "faltantes", "comparacao"]:
        assert (d / "saida2" / "tabelas" / f"{f}.tex").exists(), f
