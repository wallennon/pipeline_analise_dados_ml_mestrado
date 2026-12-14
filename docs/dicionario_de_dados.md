# Dicionário de dados

Bases lidas e geradas pelo código, na ordem em que aparecem no processamento. Os tipos seguem a nomenclatura do `pandas`.

| Base | Origem | Resolução e período | Produzida ou lida por |
|---|---|---|---|
| 1. Estação convencional 82791 | INMET, BDMEP | Diária, 2000–2025 | `carregar_inmet()` |
| 2. Estação automática A321 | INMET, BDMEP | Diária, desde 20/07/2007 | `carregar_inmet()` |
| 3. Série diária combinada | Derivada de 1 e 2 | Diária, 2000–2025 | `preencher_com_automatica()`, `eto_hargreaves()` |
| 4. Séries mensal e anual | Derivada de 3 | Mensal e anual | `indices_mensais()`, `indices_anuais()` |
| 5. Índices de vegetação | NASA (MOD13Q1, MCD12Q1) via ORNL DAAC; IBGE | 16 dias, 2000–2025 | `extrair_vegetacao_ornl.py`, `carregar_vegetacao()` |
| 6. Matriz do E1 | Derivada de 4 e 5 | Mensal | `dataset_e1()` |
| 7. Matriz do E2 | Derivada de 3 | Diária | `dataset_e2()` |
| 8. Saídas | Todas | — | `rodar()` |

## 1. Estação convencional 82791

CSV do BDMEP com bloco de metadados antes do cabeçalho, separador `;`, decimal `,` e ausentes como `null`. Arquivo usado: `dados_82791_D_2000-01-01_2026-08-05.csv`.

| Coluna no BDMEP | Nome no código | Unidade | Uso e validação |
|---|---|---|---|
| Data Medicao | `data` | — | Chave; série reindexada ao calendário diário completo |
| PRECIPITACAO TOTAL, DIARIO(mm) | `precipitacao_mm` | mm | Válida de 0 a 300 |
| TEMPERATURA MAXIMA, DIARIA(°C) | `temp_max_c` | °C | Válida de 15 a 45; anulada se menor que a mínima |
| TEMPERATURA MINIMA, DIARIA(°C) | `temp_min_c` | °C | Válida de 5 a 35; anulada se maior que a máxima |
| TEMPERATURA MEDIA COMPENSADA, DIARIA(°C) | `temp_media_comp_c` | °C | Válida de 10 a 40; só na sensibilidade da ETo |
| UMIDADE RELATIVA DO AR, MEDIA DIARIA(%) | `umidade_rel_pct` | % | Válida de 10 a 100 |
| INSOLACAO TOTAL, DIARIO(h) | `insolacao_h` | h | Só na tabela de faltantes |
| VENTO, VELOCIDADE MEDIA DIARIA(m/s) | `vento_ms` | m/s | Só na tabela de faltantes |
| EVAPORACAO DO PICHE, DIARIA(mm) | `evaporacao_piche_mm` | mm | Lida; não usada |
| (criada) | `no_arquivo` | — | `bool`: a data constava do CSV? |
| (criada) | `ano`, `mes`, `dia_ano` | — | Derivadas de `data` |

## 2. Estação automática A321

Mesmo formato; os nomes das colunas trazem `(AUT)`. Arquivo usado: `dados_A321_D_2007-07-20_2026-11-28.csv`.

| Coluna no BDMEP | Nome no código | Uso |
|---|---|---|
| PRECIPITACAO TOTAL, DIARIO (AUT)(mm) | `precipitacao_mm` | Preenche falhas, sem correção |
| TEMPERATURA MAXIMA, DIARIA (AUT)(°C) | `temp_max_c` | Preenche falhas, com correção de viés mensal |
| TEMPERATURA MINIMA, DIARIA (AUT)(°C) | `temp_min_c` | Preenche falhas, com correção de viés mensal |
| UMIDADE RELATIVA DO AR, MEDIA DIARIA (AUT)(%) | `umidade_rel_pct` | Preenche falhas, com correção de viés mensal e limite de 100 |

## 3. Série diária combinada (2000–2025, 9.497 dias)

Dias sem valor na 82791 recebem o valor do mesmo dia na A321. O viés mensal (A321 − 82791) de temperaturas e umidade é estimado em 2012–2017. A temperatura média compensada é descartada.

| Coluna | Unidade | Dias válidos | Faltantes | Faixa |
|---|---|---|---|---|
| `precipitacao_mm` | mm | 8.643 | 9,0% | 0,0 a 258,2 |
| `temp_max_c` | °C | 8.674 | 8,7% | 25,8 a 39,7 |
| `temp_min_c` | °C | 8.268 | 12,9% | 14,7 a 26,4 |
| `umidade_rel_pct` | % | 8.539 | 10,1% | 12,0 a 100,0 |
| `eto_mm` | mm/dia | 8.245 | 13,2% | 2,13 a 7,75 |

`eto_mm`: Hargreaves-Samani, com Tmed = (Tmáx + Tmín)/2 e radiação extraterrestre pela latitude −7,0536°.

## 4. Séries mensal e anual

| Coluna | Série | Definição |
|---|---|---|
| `ano`, `mes` | ambas | Chaves (`mes` só na mensal) |
| `n_dias` | ambas | Dias do calendário no período |
| `temp_max_c`, `temp_min_c`, `umidade_rel_pct` | ambas | Médias dos dias válidos (mínimo de 70% no mês e 90% no ano) |
| `precipitacao_mm` | ambas | Soma; exige 90% dos dias no mês; no ano, 90% e nenhum mês abaixo de 80% |
| `eto_mm` | ambas | Média diária válida × `n_dias` |
| `frac_validos_p`, `frac_validos_eto` | ambas | Fração de dias válidos |
| `pior_mes_frac_p` | anual | Menor fração mensal de chuva válida |
| `ia` | ambas | P/ETo, só com as duas válidas |
| `classificacao` | anual | Classe da UNEP |
| `temp_media` | anual | (Tmáx + Tmín)/2 |
| `cluster` | anual | Grupo do K-means (k = 3) |
| `data_ref` | mensal | Dia 15 do mês |

## 5. Índices de vegetação

Fontes: limite municipal de Patos (IBGE 2510808, API de malhas v3), MOD13Q1 v6.1 (250 m, 16 dias) e MCD12Q1 v6.1 de 2020 (500 m), ambos pelo serviço REST do ORNL DAAC.

| Banda ou coluna | Origem | Uso |
|---|---|---|
| `250m_16_days_NDVI`, `250m_16_days_EVI` | MOD13Q1 | Índices do pixel (× 0,0001); válidos acima de −2000 |
| `250m_16_days_red_reflectance`, `250m_16_days_NIR_reflectance` | MOD13Q1 | Reflectâncias (× 0,0001), para o SAVI |
| `250m_16_days_pixel_reliability` | MOD13Q1 | Ficam só 0 (bom) e 1 (marginal) |
| `LC_Type1` | MCD12Q1 | Exclui a classe 13 (urbana) |
| `data` | CSV | Início da composição |
| `ndvi`, `evi`, `savi` | CSV | Médias espaciais nos pixels válidos; SAVI = 1,5 (NIR − RED)/(NIR + RED + 0,5) |
| `n_pixels` | CSV | Pixels válidos na composição |

595 composições, de 18/02/2000 a 19/12/2025.

## 6. Matriz do E1 (mensal)

| Coluna | Papel | Definição |
|---|---|---|
| `ndvi` | alvo | NDVI do mês t |
| `p_acum_1m_l1`, `p_acum_3m_l1`, `p_acum_6m_l1` | preditor | Chuva acumulada em 1, 3 e 6 meses terminando em t−1 |
| `temp_max_c_l1..3`, `temp_min_c_l1..3`, `umidade_rel_pct_l1..3`, `eto_mm_l1..3`, `ia_l1..3` | preditor | Defasagens de 1 a 3 meses |
| `mes_sin`, `mes_cos` | preditor | Mês codificado em seno e cosseno |
| `ndvi_l1` | preditor (E1b) | NDVI de t−1; também é a persistência |

E1a: 20 preditores. E1b: 21. Os dois usam os mesmos meses.

## 7. Matriz do E2 (diária)

| Coluna | Papel | Definição |
|---|---|---|
| `alvo` | alvo | ETo do dia t+h (h = 1 ou 7) |
| `temp_max_c_m7/m14/m30`, `temp_min_c_m7/m14/m30`, `umidade_rel_pct_m7/m14/m30` | preditor | Médias móveis terminando em t |
| `precipitacao_mm_s7/s14/s30`, `eto_mm_s7/s14/s30` | preditor | Somas móveis terminando em t |
| `eto_l0..2`, `tmax_l0..2`, `tmin_l0..2` | preditor | Valores de t, t−1 e t−2; `eto_l0` é também a persistência |
| `doy_sin`, `doy_cos` | preditor | Dia do ano em seno e cosseno |
| `dia_ano_alvo` | auxiliar | Dia do ano de t+h, para a climatologia |

26 preditores. As janelas aceitam até 20% de dias sem dado.

## 8. Saídas

- `v4.json`: configuração e todos os resultados (`faltantes`, `concordancia`, `divergencia_anual`, `dias_preenchidos`, `anual`, `tendencias`, `mk_sazonal_ia`, `projecao`, `centroides`, `comparacao`, `estacoes`, `e1`, `e2`, `spearman_e1`, `veg_anual`, `dicionario`).
- `tabelas/*.tex`: fragmentos `tabular` usados no texto.
- `figuras/*.png`: `tendencias.png`, `e1_teste.png`, `e2_teste.png`.
