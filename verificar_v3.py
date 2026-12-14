"""Confere se o modo v3 do pipeline reproduz os números do notebook v3
(saídas salvas em Convencional-analise_desertificacao_GEE_v3.ipynb).

Uso: python verificar_v3.py dados_82791_D_2000-01-01_2026-08-05.csv
Se tudo bater, o carregador está correto e as diferenças da v4 vêm só das
mudanças metodológicas.
"""
import sys

import numpy as np

import pipeline as pl

# Saída do notebook v3 (célula 15): ano -> (P, Tmax, Tmin, Tmed, UR, ETP, IA)
V3_ANUAL = {
    2000: (749.28, 33.910820, 22.103883, 27.369592, 58.446989, 1911.329191, 0.392020),
    2005: (844.188639, 34.304646, 22.484692, 27.809582, 60.579781, 1928.862032, 0.437661),
    2012: (219.6, 35.393169, 23.105738, 28.483607, 55.235246, 1997.122705, 0.109958),
    2020: (845.182759, 34.754849, 21.322562, 27.787853, 63.941130, 2059.879088, 0.410307),
    2025: (465.970947, 35.310358, 19.352602, 27.639680, 79.132272, 2228.992311, 0.209050),
}
V3_MK = {  # variável -> (p MK, Sen, ano Pettitt [último antes da ruptura], p Pettitt)
    "precipitacao_mm": (0.377960, -5.942974, 2011, 0.156837),
    "temp_max_c": (0.003620, 0.041554, 2011, 0.009161),
    "temp_min_c": (0.052421, -0.058483, 2019, 0.123782),
    "temp_media": (0.145741, 0.010474, 2011, 0.004575),
    "eto_mm": (0.000946, 7.819552, 2019, 0.037459),
    "ia": (0.158345, -0.004776, 2009, 0.074708),
}
V3_PROJ = {2035: 0.161290, 2050: 0.089651}


def main(caminho):
    r = pl.rodar_v3(caminho, pl.Config(modo="v3"))
    a = r["anual"].set_index("ano")
    falhas = 0
    cols = ["precipitacao_mm", "temp_max_c", "temp_min_c", "temp_media", "umidade_rel_pct", "eto_mm", "ia"]
    for ano, ref in V3_ANUAL.items():
        got = a.loc[ano, cols].to_numpy(dtype=float)
        ok = np.allclose(got, ref, rtol=1e-4)
        falhas += not ok
        print(f"{ano}: {'OK ' if ok else 'DIF'} {np.round(got, 4)}")
    t = r["tendencias"].set_index("variavel")
    for v, (p, sen, ano_pt, p_pt) in V3_MK.items():
        got = (t.loc[v, "p"], t.loc[v, "sen"], t.loc[v, "pettitt_ano_ultimo_antes"], t.loc[v, "pettitt_p"])
        ok = np.allclose(got, (p, sen, ano_pt, p_pt), rtol=1e-3)
        falhas += not ok
        print(f"{v:16s}: {'OK ' if ok else 'DIF'} p={got[0]:.6f} sen={got[1]:.6f} pettitt={got[2]} p={got[3]:.6f}")
    pj = r["projecao"].set_index("ano")
    for ano, ref in V3_PROJ.items():
        ok = abs(pj.loc[ano, "ia"] - ref) < 1e-4
        falhas += not ok
        print(f"projeção {ano}: {'OK ' if ok else 'DIF'} {pj.loc[ano, 'ia']:.6f}")
    print("\nREPRODUÇÃO DA V3:", "OK" if falhas == 0 else f"{falhas} divergência(s)")
    return falhas


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
