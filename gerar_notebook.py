"""Gera notebook_v4.ipynb (Colab) embutindo pipeline.py, verificar_v3.py e a extração MODIS."""
import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

pipeline_src = open("pipeline.py", encoding="utf-8").read()
verif_src = open("verificar_v3.py", encoding="utf-8").read()

ornl_src = open("extrair_vegetacao_ornl.py", encoding="utf-8").read()

nb = nbf.v4.new_notebook()
nb.cells = [
    md("# Análise de aridização em Patos-PB — v4\n\n"
       "Versão revisada do experimento (a v3 fica intacta). Mudanças principais:\n\n"
       "1. **Sem imputação climatológica**: falhas ficam ausentes; completude medida por valores válidos; "
       "anos com <90% de dias válidos ou com algum mês com <80% de chuva registrada são excluídos.\n"
       "2. **ETo de Hargreaves-Samani com Tmed = (Tmáx+Tmín)/2** (FAO-56); sensibilidade à Tmed compensada reportada.\n"
       "3. **Projeção do IA ancorada na reta de Sen** (não no último ano observado).\n"
       "4. **Mann-Kendall modificado (Hamed & Rao)** ao lado do clássico; MK sazonal reportado.\n"
       "5. **E1**: NDVI(t) com clima defasado (sem EVI/SAVI); variante com NDVI(t-1).\n"
       "6. **E2**: ETo(t+1) e ETo(t+7) com variáveis até t (sem dia da semana).\n"
       "7. **Baselines** (persistência e climatologia), skill score, busca de hiperparâmetros com "
       "TimeSeriesSplit + gap, importância por permutação no teste, Spearman.\n\n"
       "8. **Estação automática A321** (opcional, recomendada): preenche os dias sem medição da convencional.\n"
       "9. **Vegetação pelo ORNL DAAC** (NASA), sem login: município de Patos (IBGE) sem a área urbana.\n\n"
       "**Como rodar:** execute as células em ordem. No fim, baixe `saida_v4.zip` e o CSV de vegetação."),
    code("!pip -q install xgboost scipy scikit-learn"),
    md("## 1. Dados do INMET (estação convencional 82791)\nO mesmo CSV do BDMEP usado na v3."),
    code('import os\nCAMINHO_INMET = "/content/dados_82791_D_2000-01-01_2026-08-05.csv"\n'
         'if not os.path.exists(CAMINHO_INMET):\n    from google.colab import files\n'
         '    up = files.upload()\n    CAMINHO_INMET = "/content/" + next(iter(up))\nprint(CAMINHO_INMET)'),
    md("### Estação automática A321\nCSV diário do BDMEP. Se não for usar, deixe `CAMINHO_AUTO = None`."),
    code('CAMINHO_AUTO = "/content/dados_A321_D_2007-07-20_2026-11-28.csv"\n'
         'if not os.path.exists(CAMINHO_AUTO):\n    from google.colab import files\n'
         '    up = files.upload()\n    CAMINHO_AUTO = "/content/" + next(iter(up)) if up else None\nprint(CAMINHO_AUTO)'),
    md("## 2. Índices de vegetação (MODIS MOD13Q1, ORNL DAAC, sem login)\nLeva alguns minutos."),
    code("%%writefile extrair_vegetacao_ornl.py\n" + ornl_src),
    code('CAMINHO_VEG = "/content/veg_municipio_semurbano.csv"\n'
         '!python extrair_vegetacao_ornl.py --saida "$CAMINHO_VEG"'),
    md("## 3. Código do pipeline (idêntico a `experimentos/v4/pipeline.py` no repositório)"),
    code("%%writefile pipeline.py\n" + pipeline_src),
    code("%%writefile verificar_v3.py\n" + verif_src),
    md("## 4. Verificação: o modo v3 reproduz os números do notebook anterior?\n"
       "Se aparecer `REPRODUÇÃO DA V3: OK`, o carregador está correto e toda diferença da v4 vem das mudanças de método."),
    code("!python verificar_v3.py \"$CAMINHO_INMET\""),
    md("## 5. Execução da v4"),
    code("import importlib, pipeline as pl\nimportlib.reload(pl)\n"
         "r = pl.rodar(CAMINHO_INMET, CAMINHO_VEG, pl.Config(), 'saida_v4', caminho_auto=CAMINHO_AUTO)\n"
         "print(r['faltantes'].round(1).to_string(index=False))\n"
         "print(r['tendencias'][['variavel','n','p','p_hamed_rao','sen','sen_ic_min','sen_ic_max','pettitt_ano_mudanca','pettitt_p']].to_string(index=False))\n"
         "print('MK sazonal IA:', r['mk_sazonal_ia'])\nprint(r['projecao'])"),
    code("for chave in ('e1', 'e2'):\n    for exp, res in r[chave].items():\n"
         "        print(f'\\n== {exp}  (treino={res[\"n_treino\"]}, teste={res[\"n_teste\"]})')\n"
         "        for b, m in res['baselines'].items(): print(f'  baseline {b:14s} RMSE={m[\"rmse\"]:.4f} R2={m[\"r2\"]:.3f}')\n"
         "        for n, m in res['modelos'].items():\n"
         "            print(f'  {n:22s} RMSE={m[\"rmse\"]:.4f} R2={m[\"r2\"]:.3f} skill_clim={m[\"skill_vs_climatologia\"]:.3f} '\n"
         "                  f'skill_pers={m[\"skill_vs_persistência\"]:.3f} hp={m[\"hiperparametros\"]}')"),
    md("## 6. Download dos resultados\nEnvie `saida_v4.zip` e o CSV de vegetação ao orientador."),
    code("import shutil, sys, sklearn, xgboost, pandas, scipy\n"
         "open('saida_v4/versoes.txt','w').write(f'python {sys.version}\\nsklearn {sklearn.__version__}\\n'\n"
         "    f'xgboost {xgboost.__version__}\\npandas {pandas.__version__}\\nscipy {scipy.__version__}\\n')\n"
         "shutil.copy(CAMINHO_VEG, 'saida_v4/')\nshutil.make_archive('saida_v4', 'zip', 'saida_v4')\n"
         "from google.colab import files\nfiles.download('saida_v4.zip')"),
]
nb.metadata["colab"] = {"provenance": []}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nbf.write(nb, "notebook_v4.ipynb")
print("notebook_v4.ipynb gerado")
