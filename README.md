# Aridização em Patos-PB: pipeline de dados e aprendizado de máquina

Código-fonte da pesquisa de mestrado **“Aplicação de Machine Learning para prever tendências de aridização em regiões semiáridas”**, do Programa de Pós-Graduação em Tecnologia da Informação (PPGTI) do Instituto Federal da Paraíba (IFPB), Campus João Pessoa.

- **Autor:** Wallennon Germano Dunga
- **Orientador:** Prof. Dr. Diego Ernesto Rosa Pessoa
- **Coorientador:** Prof. Dr. Marcelo Iury de Sousa Oliveira (UFPB)

O repositório reproduz todas as tabelas e figuras de resultados do texto de qualificação (versão `v4`). Um único *script* (`pipeline.py`) lê os dados brutos, faz o controle de qualidade, calcula os indicadores climáticos, aplica os testes de tendência, treina e avalia os modelos e escreve as tabelas em LaTeX e as figuras. Nenhum número do texto é transcrito à mão.

## O que o código faz

```text
BDMEP/INMET 82791 (convencional) ─┐
BDMEP/INMET A321  (automática)  ──┼─► controle de qualidade ─► série diária combinada ─► ETo e IA ─► testes de tendência
                                  │   (faixas físicas,          (falhas da 82791 preenchidas      (Mann-Kendall, Hamed-Rao,
                                  │    Tmáx < Tmín)              pela A321, com correção de viés)    sazonal, Sen, Pettitt)
ORNL DAAC (NASA): MOD13Q1 ────────┴─► NDVI, EVI, SAVI do município sem área urbana ─► médias mensais
                                                                                       │
                                        E1: NDVI(t) a partir do clima até t−1 ◄────────┤
                                        E2: ETo(t+1) e ETo(t+7) a partir de dados até t ◄┘
                                        Random Forest e XGBoost × persistência e climatologia
```

1. **Ingestão sem imputação.** O CSV do BDMEP é lido com detecção de codificação e da linha de cabeçalho, os nomes das colunas são normalizados e a série é reindexada a um calendário diário contínuo. Dias sem medição continuam como ausentes (`NaN`).
2. **Controle de qualidade.** Valores fora de faixas físicas plausíveis e dias com temperatura máxima menor que a mínima são anulados.
3. **Duas estações.** Os dias sem medição na convencional (82791) recebem a medição do mesmo dia da automática (A321), a cerca de 3 km. Temperaturas e umidade da A321 são corrigidas pelo viés médio de cada mês, estimado em 2012–2017. A chuva entra sem correção.
4. **Indicadores.** ETo diária por Hargreaves-Samani (FAO-56) e índice de aridez IA = P/ETo, com regras de completude por mês e por ano e classes da UNEP.
5. **Tendência.** Mann-Kendall clássico e modificado (Hamed e Rao, 1998), Mann-Kendall sazonal, inclinação de Theil-Sen com IC95% e teste de Pettitt. Inclui K-means exploratório e projeção ilustrativa do IA.
6. **Vegetação.** NDVI, EVI e SAVI do produto MODIS MOD13Q1 v6.1, baixados do serviço público do ORNL DAAC, recortados pelo limite municipal do IBGE, sem a área urbana (MCD12Q1, classe 13) e com filtro de qualidade do pixel.
7. **Aprendizado de máquina.** Divisão cronológica 80/20, seleção de hiperparâmetros por `TimeSeriesSplit` com intervalo de separação, comparação com persistência e climatologia (*skill score*), importância por permutação no teste e correlação de Spearman.
8. **Sensibilidade.** O mesmo *pipeline* roda as configurações alternativas citadas no texto: só a convencional, falhas preenchidas por climatologia, A321 sem correção de viés e completude mínima de 95%.

## Estrutura

| Arquivo | Papel |
|---|---|
| `pipeline.py` | Todo o processamento: carga, qualidade, duas estações, ETo/IA, tendências, E1, E2, tabelas e figuras |
| `extrair_vegetacao_ornl.py` | Extração de NDVI/EVI/SAVI pelo serviço do ORNL DAAC (NASA), sem cadastro |
| `extrair_vegetacao.py` | Alternativa pelo Google Earth Engine (exige conta e projeto no Google Cloud) |
| `notebook_v4.ipynb` | Versão para o Google Colab, com todas as etapas |
| `gerar_notebook.py` | Gera o `notebook_v4.ipynb` a partir dos *scripts* |
| `verificar_v3.py` | Confere se o modo `v3` reproduz os números da versão anterior do estudo |
| `test_pipeline.py` | Testes automatizados (`pytest`) |
| `sintetico.py` | Dados sintéticos usados só pelos testes |
| `data/` | Lugar dos CSVs de entrada (não versionados; ver `data/README.md`) |
| `docs/dicionario_de_dados.md` | Dicionário de dados de todas as bases |

## Instalação

Python 3.10 ou mais recente.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No macOS, o XGBoost precisa da biblioteca OpenMP (`brew install libomp`, ou use um Python do Anaconda).

## Como executar

**1. Baixe os dados do INMET** e coloque os CSVs em `data/` (instruções em `data/README.md`).

**2. Extraia os índices de vegetação** (alguns minutos; as respostas ficam em cache em `saida/cache_ornl/`):

```bash
python extrair_vegetacao_ornl.py --saida data/veg_municipio_semurbano.csv
```

**3. Rode o pipeline:**

```bash
python pipeline.py \
  --inmet      data/dados_82791_D_2000-01-01_2026-08-05.csv \
  --inmet-auto data/dados_A321_D_2007-07-20_2026-11-28.csv \
  --veg        data/veg_municipio_semurbano.csv \
  --out        saida
```

Os resultados ficam em `saida/`: `v4.json` (todos os números), `tabelas/*.tex` (fragmentos `tabular` usados no texto) e `figuras/*.png`. A mesma análise só com a estação convencional vai para `saida/so_convencional/`.

Também é possível usar o atalho `make` (ver `Makefile`): `make instalar`, `make vegetacao`, `make experimento` e `make testes`.

**Pelo Google Colab:** abra `notebook_v4.ipynb`, execute as células em ordem e baixe `saida_v4.zip` no fim.

## Testes

```bash
pytest -v test_pipeline.py
```

São 15 testes, que verificam:

- as estatísticas contra o `scipy` (Mann-Kendall contra o tau de Kendall, Theil-Sen, inflação de variância de Hamed-Rao sob autocorrelação e localização da ruptura de Pettitt);
- que nada é imputado e que um ano com um mês chuvoso incompleto é excluído;
- **a ausência de vazamento temporal**: no E2, os preditores de um dia não mudam quando se alteram os dados posteriores; no E1, os preditores vêm só de meses anteriores e não incluem EVI nem SAVI;
- o preenchimento pela A321, que só ocupa os dias sem dado e aplica a correção de viés;
- a execução de ponta a ponta com dados sintéticos, com uma e com duas estações.

A execução leva cerca de 10 minutos.

## Fontes de dados

| Base | Origem | Acesso |
|---|---|---|
| Estação convencional 82791 (Patos-PB), diária, 2000–2025 | INMET, BDMEP | https://bdmep.inmet.gov.br/ |
| Estação automática A321 (Patos), diária, desde 20/07/2007 | INMET, BDMEP | https://bdmep.inmet.gov.br/ |
| MOD13Q1 v6.1 (NDVI, EVI, reflectâncias, confiabilidade do pixel), 250 m, 16 dias | NASA LP DAAC, via ORNL DAAC | https://modis.ornl.gov/rst/api/v1 |
| MCD12Q1 v6.1 (cobertura da terra, IGBP), 2020, 500 m | NASA LP DAAC, via ORNL DAAC | https://modis.ornl.gov/rst/api/v1 |
| Limite municipal de Patos (código 2510808) | IBGE, API de malhas v3 | https://servicodados.ibge.gov.br/api/docs/malhas?versao=3 |

## Como citar

Use o arquivo `CITATION.cff` ou:

> DUNGA, W. G. **Pipeline de dados e aprendizado de máquina para a análise de aridização em Patos-PB**. Versão 4.0. João Pessoa: IFPB, 2026. Disponível em: <https://github.com/wallennon/pipeline_analise_dados_ml_mestrado>.

## Licença

Código sob a licença MIT (`LICENSE`). Os dados pertencem às instituições de origem (INMET, NASA e IBGE) e seguem as políticas de uso de cada uma.
