# Dados de entrada

Os arquivos de dados não são versionados (estão no `.gitignore`). Coloque nesta pasta:

| Arquivo | Conteúdo | Como obter |
|---|---|---|
| `dados_82791_D_2000-01-01_2026-08-05.csv` | Estação convencional 82791, Patos-PB, dados diários | BDMEP, abaixo |
| `dados_A321_D_2007-07-20_2026-11-28.csv` | Estação automática A321, Patos, dados diários | BDMEP, abaixo |
| `veg_municipio_semurbano.csv` | NDVI, EVI e SAVI por composição de 16 dias | `python extrair_vegetacao_ornl.py --saida data/veg_municipio_semurbano.csv` |

Os nomes podem ser outros: o *pipeline* recebe os caminhos por argumento.

## Download no BDMEP (INMET)

1. Acesse https://bdmep.inmet.gov.br/ e informe um e-mail para receber o arquivo.
2. Escolha **dados diários**, o tipo de estação (**convencional** para a 82791, **automática** para a A321), o período e a estação **PATOS (PB)**.
3. Marque todas as variáveis e o formato **CSV**, com separador decimal **vírgula**.
4. O INMET envia um link por e-mail; o arquivo traz um bloco de metadados da estação antes do cabeçalho das colunas.

O `pipeline.py` encontra o cabeçalho sozinho, aceita UTF-8 ou Latin-1 e reconhece as colunas das duas estações (as da automática trazem `(AUT)` no nome). As colunas usadas estão em `docs/dicionario_de_dados.md`.

## Vegetação

`extrair_vegetacao_ornl.py` não precisa de cadastro. Ele baixa o limite municipal do IBGE e os recortes do MOD13Q1 e do MCD12Q1 pelo serviço REST do ORNL DAAC, em blocos de 10 datas, com até 4 requisições simultâneas e repetição em caso de falha. As respostas ficam em cache (`saida/cache_ornl/`), e uma nova execução não baixa de novo o que já foi baixado.
