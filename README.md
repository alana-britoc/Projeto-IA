# Predição de Defeitos Just-in-Time com Machine Learning

[![Testes](https://github.com/alana-britoc/Projeto-IA/actions/workflows/testes.yml/badge.svg)](https://github.com/alana-britoc/Projeto-IA/actions/workflows/testes.yml)

Projeto da disciplina de Inteligência Artificial. A equipe replica e estende o artigo *Deep Just-in-Time Defect Prediction: How Far Are We?* (Zeng et al., ISSTA 2021).

**Painel online:** https://commit-limpo.streamlit.app

## Equipe

**Nome da equipe:** Commit Limpo

| Integrante | Conta no GitHub | Responsabilidade inicial |
| --- | --- | --- |
| Alana de Brito Cavalcanti | `@alana-britoc` | Carregamento dos dados, reprodução do LApredict e do LR-JIT, script de experimentos e README |
| João Araújo | `@joaogabrielarj` | Random Forest, HistGradientBoosting, SVM e MLP |
| Luiz Tenório | `@luiztcn78` | Métricas do DeepJIT e do CC2Vec a partir dos resultados dos autores |
| Ocimar Schroeder Junior | `@OcimarSchroederJR` | Comparação final: tabelas, gráficos e testes estatísticos |

## Descrição geral

Predição de defeitos *just-in-time* (JIT) tenta prever, no momento do commit, se ele vai introduzir um defeito. Com isso a revisão de código pode priorizar os commits mais arriscados enquanto a mudança ainda está fresca para quem a fez.

O artigo-base comparou modelos de deep learning (DeepJIT e CC2Vec) com modelos simples. A conclusão foi que o LApredict, uma regressão logística que usa só o número de linhas adicionadas (`la`), fica no mesmo nível ou acima dos modelos profundos.

**Objetivo:** reproduzir os baselines do artigo e testar se outros modelos clássicos de Machine Learning superam o LApredict nas mesmas condições. Os modelos testados são Random Forest, HistGradientBoosting, LightGBM, XGBoost, SVM e MLP, todos com as 14 features de Kamei, e um ensemble com soft voting entre os quatro modelos de árvore.

**Dados:** commits de seis projetos open source (qt, openstack, jdt, platform, gerrit e go), disponibilizados pelos autores do artigo. Cada commit tem 14 features de Kamei e um rótulo indicando se introduziu defeito. A origem e o formato estão em [`data/README.md`](data/README.md).

**Cenários avaliados:**

- **WP (within-project):** treino nos primeiros 80% dos commits do projeto, em ordem cronológica, e teste nos 20% finais
- **CP (cross-project):** treino nos outros cinco projetos e teste nos mesmos 20% finais, como no artigo. Parte do treino é mais recente que o teste
- **CP cronológico (`CP_crono`):** o mesmo teste do CP, mas o treino só tem os commits dos outros projetos anteriores ao primeiro commit de teste, como seria num uso real. O treino cai para 21% (jdt) a 90% (go) do CP

**Métricas:** AUC, PR-AUC, F1 e MCC. O limiar de decisão do F1 e do MCC é escolhido nos 20% finais do treino, nunca no teste.

**Métricas de esforço:** medem quantos defeitos se encontra revisando só parte das linhas alteradas, o que conversa com o uso prático da predição. O esforço de um commit é `la + ld` (linhas adicionadas e removidas), e os commits são revisados em ordem de densidade de risco (probabilidade dividida pelo esforço), como em Kamei et al. (2013).

- **Popt:** área sob a curva de esforço acumulado × defeitos encontrados, normalizada entre a pior ordem (0) e a ordem ótima (1).
- **Recall@20%:** fração dos commits com defeito encontrados revisando, nessa ordem, os commits que somam até 20% das linhas do teste.

Com essa ordem, o tamanho do commit pesa muito: revisar do menor para o maior, sem modelo nenhum, já dá Popt 0,872 e Recall@20% 0,683 na média dos 6 projetos. Essa é a **referência sem modelo** (`results/metrics/esforco_referencia.csv`), e o mérito de um modelo nessas métricas é o quanto ele passa dela.

## Estrutura do repositório

```text
.
├── .github/                  # modelos de issue e PR e o workflow dos testes
├── data/
│   ├── raw/                  # datasets dos autores (não versionados)
│   ├── processed/
│   ├── reference/            # Tabela 8 do artigo, para comparação
│   └── README.md
├── src/
│   ├── app.py                # painel (Streamlit), com as duas páginas abaixo
│   ├── resultados.py         # página de resultados
│   ├── dashboard.py          # dados e gráficos da página de resultados
│   ├── simulador.py          # página do simulador de commit
│   ├── data/loader.py        # leitura dos CSVs, divisão WP, CP e CP cronológico e features de tempo
│   ├── data/apachejit.py     # leitura do ApacheJIT
│   ├── data/szz.py           # passos do SZZ (referências, diff e blame)
│   ├── preprocessing/        # padronização das features
│   ├── models/
│   │   ├── registry.py        # modelos e espaços de busca de hiperparâmetros
│   │   ├── search.py          # algoritmo genético e PSO para a busca
│   │   ├── balance.py         # nenhum tratamento, class_weight ou SMOTE
│   │   ├── ensemble.py        # soft voting entre os quatro modelos de árvore
│   │   ├── lapredict_variants.py # LApredict com log, teto e posto do la
│   │   ├── encoders.py        # encoders do dia da semana e da hora do commit
│   │   ├── train_simulator.py # treina e calibra o modelo do simulador
│   │   └── simulator.py       # probabilidade e explicação com SHAP
│   └── evaluation/
│       ├── metrics.py        # AUC, PR-AUC, F1, MCC, Popt, Recall@20% e limiar
│       ├── reproduce.py      # reprodução do LApredict e do LR-JIT
│       ├── run_experiment.py # grade modelo x projeto x cenário x seed
│       ├── deep_baselines.py # métricas do DeepJIT e do CC2Vec
│       ├── effort_baseline.py # referência sem modelo das métricas de esforço
│       ├── compare.py        # comparação final contra o LApredict
│       ├── feature_importance.py # importância das features nos modelos de árvore
│       ├── shap_importance.py # SHAP geral nos modelos de árvore
│       ├── random_split.py   # divisão cronológica × aleatória
│       ├── learning_curve.py # curva de aprendizado com o histórico completo
│       ├── search_comparison.py # busca aleatória, grid, AG e PSO com o mesmo orçamento
│       ├── balance_comparison.py # nenhum tratamento, class_weight e SMOTE
│       ├── encoder_comparison.py # features de tempo com quatro encoders
│       ├── time_windows.py   # avaliação em várias janelas de seis meses
│       ├── bootstrap.py      # intervalo de confiança da diferença de AUC
│       ├── apachejit_experiment.py # generalização no ApacheJIT
│       ├── lapredict_robustness.py # LApredict com commits gigantes
│       ├── szz_go.py         # rótulos do go com outras versões do SZZ
│       ├── stats.py          # Wilcoxon, Holm e Cliff's delta
│       └── plots.py          # gráficos da comparação
├── models/
│   └── simulador.joblib      # Random Forest calibrado do simulador (versionado)
├── tests/
├── notebooks/
├── results/
│   ├── comparacao.md         # relatório da comparação final
│   ├── figures/              # gráficos da comparação
│   └── metrics/              # CSVs gerados pelos scripts
└── requirements.txt
```

## Configuração do ambiente

Use Python 3.10 ou mais recente.

```bash
git clone https://github.com/alana-britoc/Projeto-IA.git
cd Projeto-IA
python -m venv .venv
```

Ative o ambiente virtual:

```bash
# Linux ou macOS
source .venv/bin/activate
```

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Depois baixe os dados seguindo [`data/README.md`](data/README.md). Os seis projetos devem ficar em `data/raw/`.

## Como rodar

Todos os comandos são executados a partir da raiz do repositório.

**Reproduzir os baselines do artigo** (LApredict e LR-JIT), comparando com a Tabela 8:

```bash
python -m src.evaluation.reproduce
```

O resultado é salvo em `results/metrics/reproducao.csv`.

**Rodar os experimentos.** Sem argumentos, o script roda todos os modelos, projetos e cenários com a seed 0:

```bash
python -m src.evaluation.run_experiment
```

Também é possível rodar só uma parte da grade:

```bash
python -m src.evaluation.run_experiment --models random_forest svm --projects qt go --settings WP --seeds 0 1 2 3 4
```

| Opção | Valores |
| --- | --- |
| `--models` | `lapredict`, `lr_jit`, `random_forest`, `hist_gradient_boosting`, `lightgbm`, `xgboost`, `svm`, `mlp` e `ensemble` |
| `--projects` | `qt`, `openstack`, `jdt`, `platform`, `gerrit`, `go` |
| `--settings` | `WP`, `CP`, `CP_crono` |
| `--seeds` | uma ou mais seeds inteiras |
| `--n-iter` | combinações testadas na busca de hiperparâmetros (padrão 20, 0 desliga) |

Cada modelo é salvo em `results/metrics/experimentos_<modelo>.csv`. Rodar de novo a mesma combinação substitui só aquela linha. Os CSVs versionados foram gerados com as seeds 0 a 4.

**Rodar o ensemble** (#47), que faz a média das probabilidades do LightGBM, XGBoost, Random Forest e HistGradientBoosting (soft voting):

```bash
python -m src.evaluation.run_experiment --models ensemble --seeds 0 1 2 3 4
```

O ensemble não roda busca de hiperparâmetros. Cada modelo usa os `best_params` que a busca achou para aquele projeto, cenário e seed, lidos dos `experimentos_<modelo>.csv`, então esses quatro modelos precisam ter rodado antes com as mesmas seeds. O limiar, as métricas e o arquivo de saída (`experimentos_ensemble.csv`) seguem o resto da grade, e o `compare.py` inclui o ensemble sozinho. O stacking ficou de fora: o `StackingClassifier` não aceita o `TimeSeriesSplit`, e com `KFold` o meta-modelo veria commits do futuro. Nos gráficos o ensemble é preto, porque as 8 cores da paleta já estão em uso.

**Calcular as métricas do DeepJIT e do CC2Vec** a partir das predições publicadas pelos autores. É preciso clonar o [repositório dos autores](https://github.com/ZZR0/ISSTA21-JIT-DP) ao lado deste projeto:

```bash
python -m src.evaluation.deep_baselines ../ISSTA21-JIT-DP/ResultAnalysis/RQ4-T8
```

O resultado é salvo em `results/metrics/deep_baselines.csv`.

**Calcular a referência sem modelo** das métricas de esforço, que revisa do menor commit para o maior (precisa do dataset):

```bash
python -m src.evaluation.effort_baseline
```

O resultado é salvo em `results/metrics/esforco_referencia.csv`, e o `compare.py` o cita no relatório.

**Gerar a comparação final** contra o LApredict:

```bash
python -m src.evaluation.compare
```

O script lê todos os `results/metrics/experimentos_*.csv` e o `deep_baselines.csv`, e usa a AUC publicada no artigo para o DBN-JIT. A média das seeds de cada modelo é comparada com o LApredict pelo teste de Wilcoxon pareado, com correção de Holm, e pelo Cliff's delta. Cada par é um projeto × cenário, e há duas comparações:

- **como no artigo:** WP + CP (12 pares);
- **realista:** WP + CP cronológico (12 pares), feita quando existem resultados do `CP_crono`. Testar o `CP_crono` sozinho daria só 6 pares, e com 6 pares o Wilcoxon não chega a p < 0,05 depois da correção de Holm.

O script gera:

- `results/metrics/comparacao_<metrica>.csv`: AUC, PR-AUC, F1, MCC, Popt e Recall@20% por modelo, projeto e cenário
- `results/metrics/comparacao_testes.csv`: resultado dos testes estatísticos, com a coluna `cenarios` indicando a comparação
- `results/figures/*.png`: gráficos comparativos, com o Cliff's delta da comparação realista em `cliffs_delta_lapredict_realista.png`
- `results/comparacao.md`: relatório com a resposta à pergunta "algum modelo supera o LApredict?" nas duas comparações

Um modelo novo entra na comparação sozinho: basta existir o `experimentos_<modelo>.csv` e rodar o comando de novo. A única coisa a fazer à mão é dar uma cor ao modelo em `MODEL_COLORS` (`src/evaluation/plots.py`), e um teste avisa se faltar. Os 8 modelos do grupo já ocupam as 8 cores da paleta, que foi checada para daltonismo, então um nono modelo precisa substituir algum ou ficar como referência em cinza, como o DeepJIT, o CC2Vec e o DBN-JIT.

**Medir a importância das features** no Random Forest e no HistGradientBoosting (precisa do dataset):

```bash
python -m src.evaluation.feature_importance
```

Os dois modelos são treinados com os hiperparâmetros da busca (seed 0), e a importância é a queda da AUC no teste quando cada feature é embaralhada. O script também compara o HistGradientBoosting com uma versão que não pode combinar features, para medir quanto as interações ajudam. Gera `results/metrics/importancia_features.csv`, `results/metrics/importancia_interacoes.csv` e `results/figures/importancia_features.png`.

**Calcular o SHAP geral** do Random Forest, do HistGradientBoosting e do LightGBM (precisa do dataset e do `importancia_features.csv`):

```bash
python -m src.evaluation.shap_importance
```

Os modelos são treinados como no `feature_importance.py` (hiperparâmetros da busca, seed 0, WP e CP), e o SHAP é calculado numa amostra de até 2.000 commits de teste por projeto, porque no Random Forest ele é lento. Gera `results/metrics/shap_features.csv`, com a média do |SHAP| e a direção de cada feature (correlação de Spearman entre o valor da feature e o SHAP: positiva quando valores altos aumentam o risco), `results/metrics/shap_ranking.csv`, com a posição de cada feature no SHAP e na permutação, e `results/figures/shap_beeswarm.png`.

**Comparar a divisão cronológica com uma aleatória** (precisa do dataset):

```bash
python -m src.evaluation.random_split
```

O LApredict e o LightGBM são treinados nos 6 projetos (WP, seeds 0 a 4) com os hiperparâmetros da busca, duas vezes: com a divisão do artigo (80% mais antigos para treino e 20% mais recentes para teste) e sorteando os 20% de teste. Gera `results/metrics/divisao_aleatoria.csv` e `results/figures/divisao_aleatoria.png`.

**Medir se mais dados de treino ajudam** (precisa do dataset):

```bash
python -m src.evaluation.learning_curve
```

O teste é o mesmo do WP, e o treino são os commits mais recentes antes dele, em vários tamanhos: 0,25, 0,5, 1 e 2 vezes o treino atual (quando o histórico chega a isso) e todo o histórico desde 2011, que fica em `data/raw/<projeto>/50k/`. Roda o LApredict e os quatro modelos de árvore com os hiperparâmetros da busca, seeds 0 a 4. Gera `results/metrics/curva_aprendizado.csv` e `results/figures/curva_aprendizado.png`. Com `--n-iter 20`, a busca é refeita em cada tamanho, e o resultado vai para `results/metrics/curva_aprendizado_busca.csv`.

**Comparar as buscas de hiperparâmetros** (precisa do dataset):

```bash
python -m src.evaluation.search_comparison --models lightgbm --seeds 0 1 2 3 4
python -m src.evaluation.search_comparison --models random_forest --seeds 0
python -m src.evaluation.search_comparison --seeds 0
```

Compara quatro buscas no Random Forest e no LightGBM: a aleatória (`RandomizedSearchCV`, a mesma do `run_experiment`), a grid (`GridSearchCV`), um algoritmo genético e um PSO, os dois últimos em `src/models/search.py`. Todas avaliam 48 combinações, que é o tamanho da grade de cada modelo (chave `grid` no `registry.py`), e validam do mesmo jeito: `TimeSeriesSplit` com 3 folds e AUC nos 80% iniciais do treino. O AG e o PSO avaliam 8 candidatos por geração, em 6 gerações, e começam de pontos sorteados como na busca aleatória. Cada par é um projeto × cenário (WP e CP), e cada busca é comparada com a aleatória pelo Wilcoxon com Holm e pelo Cliff's delta. Cada rodada é salva assim que termina, e rodar de novo pula o que já existe, então o último comando só refaz a análise com os dois modelos. Gera `results/metrics/buscas_<modelo>.csv`, `results/metrics/resumo_buscas.csv`, `results/metrics/testes_buscas.csv` e `results/figures/buscas.png`.

Os resultados versionados usam as seeds 0 a 4 no LightGBM, com a média das seeds em cada par, e só a seed 0 no Random Forest. Uma seed do Random Forest levou 2h20, e as 5 levariam quase 12 horas.

**Comparar os tratamentos do desbalanceamento** (precisa do dataset):

```bash
python -m src.evaluation.balance_comparison --seeds 0 1 2 3 4
```

Compara três opções no LightGBM e no Random Forest: nenhum tratamento, `class_weight="balanced"` e SMOTE, definidas em `src/models/balance.py`. Nos experimentos normais o `class_weight` é uma opção da busca. Aqui ele sai da busca e fica fixo, e o resto é igual ao `run_experiment`: busca aleatória com 20 combinações, limiar nos 20% finais do treino e o mesmo teste, nos 6 projetos, em WP e CP.

O SMOTE fica num `Pipeline` do `imbalanced-learn`, que só gera exemplos no `fit`. Por isso os folds de validação da busca, o limiar e o teste ficam sem exemplos sintéticos, e um teste confere isso. Antes do SMOTE as features passam por log1p e padronização, porque ele usa distância euclidiana e sem isso o `lt` (milhares de linhas) dominaria o `entrophy` (0 a 1). Para as árvores essas transformações não mudam nada. O `fix` é 0/1, então o pipeline usa o `SMOTENC`, que sorteia uma das categorias em vez de gerar valores como 0,37.

A tabela separa os projetos desbalanceados (gerrit 11,9% de commits com defeito, qt 15%, openstack 26% e platform 36,8%) dos equilibrados (go 42,8% e jdt 48,9%). O class_weight e o SMOTE são comparados com nenhum tratamento pelo Wilcoxon com Holm e pelo Cliff's delta, nos 12 pares e só nos 8 pares dos desbalanceados. Os equilibrados têm só 4 pares, e com 4 o Wilcoxon nunca chega a p < 0,05, então eles aparecem só na tabela. Cada rodada é salva assim que termina, e rodar de novo pula o que já existe. Gera `results/metrics/balanceamento_<modelo>.csv`, fora do padrão `experimentos_*.csv` para não entrar como modelo no `compare.py`, `results/metrics/resumo_balanceamento.csv` e `results/metrics/testes_balanceamento.csv`.

**Testar features de tempo com encoders** (precisa do dataset):

```bash
python -m src.evaluation.encoder_comparison --seeds 0 1 2 3 4
```

As 14 features de Kamei são todas numéricas, então não há o que codificar nelas. Este experimento cria duas features categóricas a partir da data do commit, o dia da semana e a hora, e compara quatro encoders, definidos em `src/models/encoders.py`: ordinal, one-hot, target encoding (`TargetEncoder` do scikit-learn) e seno/cosseno, que deixa domingo perto de segunda e 23h perto de 0h. No `load_split`, as features de tempo só entram quando pedidas (`FEATURES + TIME_FEATURES`), e o padrão continua só com as de Kamei. A data está em UTC, então a hora não é a hora local de quem fez o commit. A coluna `__` dos CSVs é igual ao `bug` em todas as linhas, e o `load_split` dá erro se ela for pedida como feature.

Roda no LightGBM e no LR-JIT, porque uma árvore lida bem com o ordinal e o encoder deve pesar mais no modelo linear. O encoder fica num `Pipeline` antes do modelo e só aprende com o treino de cada ajuste, o que importa no target encoding, que usa o rótulo. O resto é igual ao `run_experiment`: busca aleatória com 20 combinações, limiar nos 20% finais do treino e o mesmo teste, nos 6 projetos, em WP e CP. Cada encoder é comparado com o modelo só com as features de Kamei pelo Wilcoxon com Holm e pelo Cliff's delta, em 12 pares. É um experimento à parte, e os resultados principais continuam só com as features de Kamei. Cada rodada é salva assim que termina, e rodar de novo pula o que já existe. Gera `results/metrics/encoders_<modelo>.csv`, `results/metrics/resumo_encoders.csv`, `results/metrics/testes_encoders.csv`, `results/metrics/defeitos_por_dia.csv`, com a taxa de commits com defeito em cada dia da semana, e `results/figures/encoders.png`.

**Avaliar em várias janelas de tempo** (precisa do dataset, com as pastas `50k`):

```bash
python -m src.evaluation.time_windows
```

Os resultados principais têm um só corte de teste por projeto, os 20% finais. Aqui o histórico completo desde 2011 é cortado em semestres (jan–jun e jul–dez), e cada semestre é um teste, com todo o histórico anterior no treino. A primeira janela começa depois de 2 anos de histórico, em janeiro de 2013. Semestres com menos de 200 commits ou menos de 20 commits com defeito ficam de fora. Os modelos são o LApredict e as quatro árvores, com os hiperparâmetros da busca do WP (seed 0), para não rodar a busca em cada janela. Como o limiar viria de uma validação dentro de cada janela, só entram as métricas que não dependem dele: AUC, PR-AUC, Popt e Recall@20%. Cada árvore é comparada com o LApredict pelo Wilcoxon com Holm e pelo Cliff's delta, com todos os pares projeto × janela. Gera `results/metrics/janelas.csv`, `results/metrics/testes_janelas.csv` e `results/figures/janelas_auc.png`, com a AUC de cada modelo em cada semestre e o período do teste do WP marcado.

**Calcular o intervalo de confiança da diferença de AUC** para o LApredict (precisa do dataset):

```bash
python -m src.evaluation.bootstrap
```

O Wilcoxon junta os projetos, mas não diz se a vantagem é real num projeto específico. Aqui o LApredict e as quatro árvores são treinados uma vez em cada projeto e cenário (WP, CP e CP cronológico), com os hiperparâmetros da busca (seed 0), e o teste é sorteado com reposição 1000 vezes. Em cada sorteio, os mesmos commits valem para os dois modelos (bootstrap pareado), e o intervalo de 95% da diferença de AUC são os percentis 2,5 e 97,5. Commits próximos no tempo se parecem, então sortear commits soltos deixa o intervalo estreito demais. Por isso há dois sorteios: o simples, de commits, e o por semanas, que sorteia semanas inteiras de commits (de segunda a domingo). O resultado principal usa o por semanas. As probabilidades no teste ficam em `data/processed/probabilidades_teste.csv`, que não é versionado, e `--reuse` refaz só o sorteio a partir delas. Gera `results/metrics/bootstrap_auc.csv` e `results/figures/bootstrap_auc.png`.

**Testar a generalização no ApacheJIT** (precisa do `apachejit_total.csv`, veja [`data/README.md`](data/README.md)):

```bash
python -m src.evaluation.apachejit_experiment --seeds 0 1 2 3 4
```

Roda o LApredict e as quatro árvores nos 13 projetos do ApacheJIT, com o mesmo procedimento da grade principal (o `run_one`): busca aleatória com 20 combinações, limiar nos 20% finais do treino e as mesmas métricas, só no cenário WP. O ApacheJIT não tem o `lt`, então as árvores usam 13 features. Cada árvore é comparada com o LApredict pelo Wilcoxon com Holm e pelo Cliff's delta, com os 13 projetos como pares (média das seeds), num experimento à parte, sem misturar com os 12 pares do dataset do artigo. Cada rodada é salva assim que termina, e rodar de novo pula o que já existe. Gera `results/metrics/apachejit_<modelo>.csv`, `results/metrics/apachejit_resumo.csv` e `results/metrics/apachejit_testes.csv`, fora do padrão `experimentos_*.csv` para o `compare.py` não misturar os dois datasets.

**Testar a robustez do LApredict a commits gigantes** (precisa do dataset com as pastas `50k`, do ApacheJIT e dos resultados da grade, das janelas e do ApacheJIT):

```bash
python -m src.evaluation.lapredict_robustness
```

Compara o LApredict original com três versões que só mudam a escala do `la` antes da regressão, definidas em `src/models/lapredict_variants.py`: `log(1 + la)`, o `la` limitado ao percentil 99 do treino (teto) e a posição do `la` entre os commits de treino (posto). Roda as quatro no dataset do artigo (WP, CP e CP cronológico), nas janelas de seis meses e no ApacheJIT, conta em quantos casos o coeficiente do `la` sai negativo e compara cada versão com o original e com o LightGBM pelo Wilcoxon com Holm e pelo Cliff's delta (no dataset do artigo, com os 12 pares WP + CP). Também injeta de 1 a 100 commits gigantes sem defeito (100 mil linhas) no treino do WP de cada projeto, para ver a partir de quantos o modelo inverte. Gera `results/metrics/lapredict_robusto.csv`, `results/metrics/lapredict_robusto_testes.csv` e `results/metrics/lapredict_injecao.csv`.

**Rotular o go com outras versões do SZZ** (precisa do dataset, do `gh` com login e dos clones do go):

```bash
mkdir clones && cd clones
git clone https://github.com/golang/go.git
# subrepositórios que já existiam em 2016-2018 (o projeto go do dataset junta todos eles)
for r in tools build gofrontend net sys crypto text mobile exp image debug perf protobuf arch \
         oauth2 review playground lint dl term sync time tour vgo; do
  git clone https://github.com/golang/$r.git
done
cd ..
python -m src.evaluation.szz_go clones --seeds 0 1 2 3 4
```

Os rótulos do dataset vêm de um SZZ simples, e no go o primeiro passo é fraco. No código dos autores (`get_go_issues`), qualquer `#N` da mensagem com N de 0 a 49.999 conta como correção, sem conferir se a issue é um defeito. O script implementa o SZZ direto com o `git blame`, em `src/data/szz.py`, e gera três rotulagens:

- **B-SZZ com qualquer #N:** imita os autores e serve para validar a implementação.
- **B-SZZ só com bugs:** só usa commits com `Fixes #N` (a convenção do go para fechar a issue), quando a issue foi fechada como resolvida e não é proposta, pedido de feature, dúvida nem documentação.
- **SZZ refinado só com bugs:** usa as mesmas correções, com os filtros do AG-SZZ e do SZZ "developer-aware". É uma aproximação do AG-SZZ, sem o grafo de anotação. Ignora mudanças só de espaço, linhas em branco ou só de comentário e arquivos de teste, e descarta candidatos posteriores à abertura da issue.

Correções que mexem em mais de 100 arquivos ficam de fora. O PySZZ não foi usado: o passo do blame é o mesmo em todas as versões, e implementar direto evita as dependências dele e deixa os filtros explícitos e testados.

O projeto go do dataset junta o `golang/go` e os subrepositórios `x/`, que usam o mesmo rastreador de issues. Com os clones, 17.908 dos 19.009 commits do WP do go (94%) são encontrados. Só eles entram, inclusive na rotulagem original, para a comparação ser justa. As issues citadas são buscadas pelo `gh api graphql` e ficam em cache em `data/processed/go_issues.json`, e os rótulos ficam em `data/processed/go_rotulos_szz.csv`. Com os rótulos em cache, rodar de novo só refaz a concordância e os modelos.

O script gera dois arquivos:

- `results/metrics/szz_go_concordancia.csv`: concordância (kappa de Cohen) de cada rotulagem com a original;
- `results/metrics/szz_go_modelos.csv`: LApredict e LightGBM retreinados com cada rotulagem (WP, busca aleatória com 20 combinações e seeds 0 a 4).

**Abrir o painel** no navegador:

```bash
streamlit run src/app.py
```

O painel abre em http://localhost:8501 e tem duas páginas, **Resultados** e **Simulador de commit**, escolhidas no menu lateral. Nenhuma das duas precisa do dataset.

A mesma versão está publicada no Streamlit Community Cloud, em https://commit-limpo.streamlit.app, e é atualizada sozinha a cada merge na `main`. O deploy instala as dependências de `src/requirements.txt`, que tem só o que o painel usa, com o scikit-learn na mesma versão do modelo do simulador.

A página de resultados lê os CSVs versionados em `results/metrics/` e usa as mesmas funções do `compare.py`, então mostra os mesmos números de `results/comparacao.md`. Na barra lateral dá para escolher a métrica, filtrar por modelo, projeto e cenário e escolher a comparação estatística (como no artigo ou realista). A página mostra:

- no topo, a resposta à pergunta "algum modelo supera o LApredict?";
- a aba **Ganho sobre o LApredict**, com a diferença média de cada modelo para o LApredict, colorida pelo resultado do teste estatístico, e a tabela com o Wilcoxon e o Cliff's delta;
- a aba **Mapa de calor**, com o valor da métrica por modelo e projeto em um cenário;
- a aba **Cenário realista**, com uma linha por modelo ligando o CP ao CP cronológico;
- a aba **Pontos**, com a média por modelo e o valor em cada projeto e cenário;
- a aba **Tabela**, com todos os resultados.

Os testes estatísticos usam sempre os 12 pares projeto × cenário. Os filtros mudam os gráficos e as tabelas, mas não os testes.

No simulador, a pessoa preenche as 14 métricas de Kamei de um commit e vê a probabilidade de ele introduzir defeito, além de quanto ele é mais arriscado que os outros commits. Os campos começam com a mediana dos commits dos 6 projetos. Abaixo do resultado, um gráfico mostra quanto cada métrica aumentou ou diminuiu o risco daquele commit, calculado com SHAP sobre o Random Forest antes da calibração. É uma demonstração: o modelo só vale para commits parecidos com os dos 6 projetos.

O modelo do simulador é um Random Forest salvo em `models/simulador.joblib`. Ele usa os hiperparâmetros que a busca escolheu mais vezes nos experimentos, com 100 árvores e profundidade máxima 12 para o arquivo ficar abaixo de 10 MB. Os commits de cada projeto são divididos em ordem de data: os primeiros 80% treinam o modelo, os 10% seguintes calibram a probabilidade e os 10% finais avaliam a calibração. A calibração escolhe entre os métodos sigmoid e isotônico pelo Brier score. Sem ela, a probabilidade média dava 43%, quase o dobro da taxa real de defeitos. O resultado fica em `results/metrics/calibracao_simulador.csv` e `results/figures/calibracao_simulador.png`.

Para treinar de novo, por exemplo depois de atualizar o scikit-learn, é preciso ter o dataset em `data/raw/`:

```bash
python -m src.models.train_simulator
```

**Testes:**

```bash
python -m pytest
```

Os mesmos testes rodam automaticamente no GitHub Actions em todo PR e em todo push na `main`.

## Resultados

| Modelo | AUC WP | AUC CP | AUC CP cronológico |
| --- | --- | --- | --- |
| Ensemble (soft voting) | 0,761 | 0,741 | 0,738 |
| LightGBM | 0,760 | 0,740 | 0,738 |
| Random Forest | 0,758 | 0,737 | 0,732 |
| XGBoost | 0,757 | 0,739 | 0,737 |
| HistGradientBoosting | 0,754 | 0,738 | 0,735 |
| MLP | 0,732 | 0,711 | 0,709 |
| **LApredict** | **0,725** | **0,725** | **0,725** |
| DeepJIT | 0,706 | 0,670 | — |
| CC2Vec | 0,706 | 0,675 | — |
| SVM | 0,693 | 0,669 | 0,665 |
| LR-JIT | 0,689 | 0,667 | 0,664 |
| DBN-JIT | 0,671 | 0,663 | — |

Média dos 6 projetos. A reprodução do LApredict chegou à mesma AUC média publicada no artigo (0,725). DeepJIT, CC2Vec e DBN-JIT não têm CP cronológico, porque os números vêm do artigo e das predições dos autores.

**Como no artigo (WP + CP):** LightGBM, XGBoost, Random Forest, HistGradientBoosting e o ensemble dos quatro superam o LApredict com diferença significativa em AUC, F1, MCC, Popt e Recall@20%, e todos menos o Random Forest também em PR-AUC. O ganho é pequeno, de 0,01 a 0,035 de AUC. O MLP empata com o LApredict em todas as métricas, e SVM, LR-JIT e os modelos de deep learning perdem em AUC, o que confirma a conclusão do artigo.

**No cenário realista (WP + CP cronológico):** a vantagem das árvores e do ensemble se mantém em AUC, PR-AUC, Popt e Recall@20%, e em MCC só para o LightGBM e o HistGradientBoosting. O XGBoost, que superava em MCC antes da entrada do ensemble, passou a empatar (p = 0,056 depois do Holm), porque com um modelo a mais a correção de Holm fica mais rígida. Em F1, nenhum modelo supera o LApredict. Do CP para o CP cronológico, a AUC das árvores cai no máximo 0,005, mesmo com o treino do jdt reduzido a 21%.

**Métricas de esforço:** revisar do menor commit para o maior, sem modelo nenhum, já dá Popt 0,872. As árvores chegam a 0,883, e o LApredict fica praticamente na referência (0,872).

**O que mais pesa no risco (SHAP):** nos três modelos de árvore, o `la` é a feature que mais mexe na previsão, seguido do `fix`. O ranking do SHAP concorda com o da importância por permutação (correlação de Spearman de 0,84 no Random Forest e 0,89 no HistGradientBoosting). As maiores diferenças são o `age`, que sobe no SHAP (3º ou 4º lugar, contra 6º ou 7º na permutação), e o `lt`, que cai (9º, contra 5º). O SHAP também mostra a direção do efeito. Mais linhas adicionadas (`la`, correlação de +0,96 a +0,99 entre o valor da feature e o SHAP), commits que corrigem defeito (`fix`, +0,75) e mais linhas removidas e arquivos alterados (`ld` e `nf`) aumentam o risco. Arquivos alterados há mais tempo (`age`, −0,72 a −0,78) e autores mais experientes (`exp`, cerca de −0,5) diminuem. O `la` liderar até nos modelos que usam as 14 features ajuda a explicar por que o LApredict, só com ele, chega tão perto.

![SHAP no teste do WP](results/figures/shap_beeswarm.png)

**Por que a divisão é cronológica:** na prática o modelo sempre prevê commits mais novos que os do treino, e a divisão cronológica é a que mede isso. Com uma divisão aleatória, a AUC do LightGBM sobe de 0,760 para 0,798, e sobe nos 6 projetos (de +0,020 no qt e no platform a +0,098 no gerrit), enquanto a do LApredict fica igual (0,725 e 0,723). A vantagem do LightGBM sobre o LApredict passaria de 0,035 para 0,076, mais que o dobro do ganho real. Commits próximos no tempo se parecem (mesmo autor, mesmos arquivos), e com a divisão aleatória o modelo de árvore encontra esses vizinhos no treino. O LApredict, que só olha o `la`, não tem como aproveitar isso. A divisão aleatória também esconde que a taxa de defeitos muda com o tempo: no gerrit ela é 13,3% no treino e 6,3% no teste. Falessi et al. (2020) chegaram a diferenças de até 0,2 de AUC entre validação cruzada e uma validação que respeita a ordem, e Song e Minku (2023) mostram que nem a divisão cronológica é totalmente realista, porque o rótulo de um commit recente pode mudar quando o defeito for encontrado depois.

![Divisão cronológica × aleatória](results/figures/divisao_aleatoria.png)

**O tamanho da amostra não limita o resultado:** no mesmo teste do WP, treinar com todo o histórico desde 2011, de 1,9 a 3,3 vezes mais commits que o treino atual, não melhora os modelos de árvore. A AUC média do LightGBM fica em 0,759, contra 0,760 com o treino atual, e com metade do treino já chega a 0,763. Só com um quarto do treino ela cai (0,748). O jdt, o menor projeto, é o único que ganha com mais histórico (+0,016 no LightGBM), e o openstack e o platform perdem (−0,007 e −0,012), porque os commits antigos se parecem menos com os do teste. Refazendo a busca de hiperparâmetros em cada tamanho (LightGBM, seed 0), o histórico todo continua sem ajudar (0,753 contra 0,758). A vantagem do LightGBM sobre o LApredict fica entre +0,023 e +0,038 em todos os tamanhos. O LApredict não muda com o treino, porque com uma feature só a ordem dos commits é a do próprio `la`. O artigo também não viu ganho com mais dados de treino (Finding 6).

![Curva de aprendizado](results/figures/curva_aprendizado.png)

**A forma de buscar os hiperparâmetros não muda o resultado:** com o mesmo orçamento de 48 avaliações, nem a grid, nem o algoritmo genético, nem o PSO superam a busca aleatória, no Random Forest ou no LightGBM, na AUC da validação ou na do teste. As médias ficam a menos de 0,004 de AUC da aleatória. O caso mais claro é a grid no LightGBM, que fica abaixo da aleatória na validação nos 12 pares (p = 0,0015 depois do Holm), mas por 0,0017 de mediana, um efeito negligível pelo Cliff's delta (−0,11), e no teste a diferença não é significativa. O PSO no LightGBM ganha da aleatória na validação em 10 dos 12 pares (p = 0,03), também com efeito negligível. O AG e o PSO também não economizam tempo: levam 1,2 vez o tempo da aleatória no LightGBM, e no Random Forest o AG leva 0,8 vez e o PSO 1,1. A grid é a mais lenta no Random Forest (1,5 vez), porque metade da grade tem 500 árvores e metade usa `max_features` 0,5. Como a AUC quase não muda entre as melhores combinações que cada busca encontra, a busca aleatória que o projeto já usa é suficiente.

![Buscas de hiperparâmetros](results/figures/buscas.png)

**Tratar o desbalanceamento não melhora os modelos:** no LightGBM e no Random Forest, nem o `class_weight` nem o SMOTE superam o modelo sem tratamento, em nenhuma métrica, nem nos 4 projetos desbalanceados (gerrit, qt, openstack e platform). Era de esperar que a AUC e o PR-AUC não mudassem, porque medem a ordenação, mas o F1 e o MCC também não melhoram. O `class_weight` muda o F1 em menos de 0,004 em média, e o SMOTE fica um pouco abaixo de não tratar: −0,008 de F1 e −0,007 de MCC no LightGBM nos desbalanceados, e −0,010 de PR-AUC no Random Forest, que perde nos 8 pares (p = 0,016 depois do Holm, efeito pequeno pelo Cliff's delta, −0,19). A explicação é o limiar. Ele é escolhido nos 20% finais do treino pelo melhor F1, e já compensa o desbalanceamento: sem tratamento o limiar médio do LightGBM é 0,32, e com `class_weight` sobe para 0,52, com o F1 praticamente igual. O SMOTE ainda custa tempo: a busca e o treino levam 3,1 vezes o tempo sem tratamento no LightGBM e 1,8 vez no Random Forest.

| Modelo | Tratamento | AUC desb. | PR-AUC desb. | F1 desb. | MCC desb. | AUC equil. | F1 equil. | MCC equil. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | nenhum | 0,763 | 0,391 | 0,418 | 0,291 | 0,719 | 0,630 | 0,304 |
| LightGBM | `class_weight` | 0,763 | 0,389 | 0,420 | 0,292 | 0,719 | 0,634 | 0,304 |
| LightGBM | SMOTE | 0,757 | 0,380 | 0,410 | 0,284 | 0,719 | 0,629 | 0,299 |
| Random Forest | nenhum | 0,762 | 0,386 | 0,422 | 0,297 | 0,717 | 0,622 | 0,292 |
| Random Forest | `class_weight` | 0,762 | 0,381 | 0,423 | 0,298 | 0,717 | 0,624 | 0,298 |
| Random Forest | SMOTE | 0,762 | 0,376 | 0,419 | 0,293 | 0,719 | 0,621 | 0,302 |

Média das seeds 0 a 4 em WP e CP. Desb. = gerrit, qt, openstack e platform (de 11,9% a 36,8% de commits com defeito); equil. = go e jdt (42,8% e 48,9%). Os testes completos estão em `results/metrics/testes_balanceamento.csv`.

**Dia e hora do commit não ajudam:** acrescentar o dia da semana e a hora às 14 features de Kamei não melhora o LightGBM nem o LR-JIT, com nenhum dos quatro encoders e em nenhuma métrica. Todos os testes contra o modelo só com Kamei dão empate. No LightGBM, a AUC muda no máximo 0,0005 e os quatro encoders dão praticamente o mesmo resultado. No LR-JIT, onde se esperava mais diferença, todos ficam um pouco abaixo do modelo só com Kamei, sem diferença significativa. O ordinal é o que menos perde (−0,0017 de AUC), e o one-hot, com 31 colunas novas, o que mais perde (−0,0047). A perda vem do CP: no LR-JIT, a AUC cai 0,008 em média no CP e sobe 0,001 no WP, e no platform CP o one-hot, o target encoding e o seno/cosseno perdem cerca de 0,04. Uma explicação provável é que o padrão de dia e hora aprendido nos outros projetos não vale para o projeto de teste. O sinal também é fraco nos dados. A sexta é o dia com mais defeitos no qt, no platform e no gerrit (empatada com a quarta no gerrit), como em Śliwerski, Zimmermann e Zeller (2005), mas só de 0,7 a 2,2 pontos percentuais acima da média do projeto, e nos outros três projetos ela não se destaca. No jdt, os commits de sábado e domingo têm mais defeitos (61% e 63%, contra 49% no total), mas são poucos.

**Juntar os quatro modelos de árvore não ajuda:** o ensemble com soft voting (média das probabilidades do LightGBM, XGBoost, Random Forest e HistGradientBoosting, cada um com os hiperparâmetros da sua busca) tem a maior AUC média, mas empata com o LightGBM sozinho em todas as métricas e nos dois cenários. A diferença média de AUC é de +0,0014 como no artigo e +0,0007 no cenário realista, o ensemble ganha em 8 e 7 dos 12 pares, nenhum Wilcoxon chega a p < 0,05 mesmo antes do Holm, e o Cliff's delta é negligível em todas as métricas. No PR-AUC ele fica até um pouco abaixo (−0,0004). Contra o LApredict, ele supera em todas as métricas como no artigo, e no cenário realista em AUC, PR-AUC, Popt e Recall@20%, com empate em F1 e MCC. Era o esperado: os quatro modelos são árvores com as mesmas 14 features e AUC entre 0,754 e 0,760, então erram nos mesmos commits e a média quase não muda a ordenação. O custo é maior: o treino leva 9,6 s em média, contra 1,1 s do LightGBM, e o ensemble ainda depende das buscas dos quatro modelos. Para este problema, o LightGBM sozinho é suficiente.

**A vantagem das árvores não depende do período de teste:** cortando o histórico completo em semestres de 2013 a 2018, com todo o histórico anterior no treino, são 66 pares projeto × janela, contra os 12 dos resultados principais. As quatro árvores superam o LApredict em AUC e PR-AUC (p < 10⁻⁷ depois do Holm, Cliff's delta grande na AUC), e o LightGBM ganha em 63 dos 66 semestres. As três derrotas são o jdt no 1º semestre de 2013 (−0,066) e o gerrit no 1º semestre de 2013 e no 2º de 2015 (−0,026 e −0,014). Em Popt e Recall@20% as árvores também ganham em 59 a 65 dos 66 pares, mas por 0,015 a 0,023, pouco perto da variação entre projetos e semestres. Por isso o Cliff's delta, que compara as duas distribuições inteiras, fica negligível (≈ 0,1), e o veredito, pela mesma regra da comparação final, é empate.

Um caso à parte é o openstack até 2015. O LApredict tem AUC de 0,25 a 0,29 nesses 6 semestres, abaixo do acaso, e a vantagem das árvores chega a 0,50. O motivo é que o coeficiente do `la` na regressão logística sai negativo, e o modelo passa a dizer que commits maiores têm menos risco, mesmo com o `la` sozinho tendo AUC de 0,75 no treino. Quem vira o sinal são poucos commits enormes e sem defeito no início do histórico (127 mil, 100 mil e 33 mil linhas adicionadas, provavelmente importações de código). Tirando só os 7 com mais de 20 mil linhas, o coeficiente volta a ser positivo. A partir de 2016 esses commits pesam menos no treino, e o LApredict volta a 0,72–0,77. É uma fragilidade do LApredict, que usa o `la` cru numa regressão linear, e as árvores não sofrem com isso porque só olham a ordem dos valores. Sem esses 6 pares, a conclusão é a mesma: as árvores superam em AUC (+0,038 a +0,042, Cliff's delta grande) e PR-AUC em 60 pares, e o ganho de AUC do LightGBM por ano fica entre +0,029 e +0,055, sem tendência de cair ou subir com o tempo. Nos 12 semestres que caem no período do teste do WP, o ganho médio é +0,035, igual ao dos resultados principais. O platform é o projeto com mais vantagem (+0,096 de AUC em média), e o qt o com menos (+0,017), mas o LightGBM ganha em todos os semestres dos dois. A figura `results/figures/janelas_auc.png` mostra a AUC de cada modelo em cada semestre.

**Projeto a projeto, a vantagem nem sempre se separa do acaso:** o intervalo de 95% da diferença de AUC para o LApredict, com o bootstrap por semanas, fica todo acima de zero em só 28 dos 72 casos (4 árvores × 6 projetos × 3 cenários). No LightGBM são 3 dos 6 projetos no WP (go, jdt e platform) e 2 no CP e no CP cronológico (go e openstack). O go é o único projeto em que as quatro árvores ficam acima de zero nos três cenários, e o platform fica acima de zero com as quatro no WP. No qt e no gerrit, nenhum intervalo fica acima de zero, em nenhum modelo ou cenário. O LightGBM no qt WP, por exemplo, vai de −0,004 a +0,024. Nenhum intervalo fica todo abaixo de zero, ou seja, em nenhum caso o LApredict é melhor com segurança. O jdt tem os intervalos mais largos (cerca de 0,09), porque o teste tem só 656 commits. Os testes de cada projeto cobrem de 31 a 42 semanas, então o intervalo reflete uma janela de 7 a 10 meses. Sortear semanas inteiras deixa o intervalo 1,24 vez mais largo que sortear commits soltos (mediana dos 72 casos, de 0,84 a 1,75 vez), e com o bootstrap simples seriam 33 casos acima de zero, em vez de 28. Isso não contradiz a comparação final: o Wilcoxon junta os 12 pares e acha uma vantagem pequena, mas consistente (as árvores ganham em 9 a 11 dos 12). O bootstrap mostra que, olhando um projeto só, esse ganho de 0,01 a 0,03 de AUC muitas vezes cabe na variação de um teste de poucos meses. A figura `results/figures/bootstrap_auc.png` mostra os intervalos.

**O resultado generaliza para o ApacheJIT:** nos 13 projetos Apache do ApacheJIT, com outros rótulos (o SZZ do PyDriller) e sem o `lt`, as quatro árvores superam o LApredict em AUC, PR-AUC, F1 e MCC (p ≤ 0,007 depois do Holm). O ganho é maior que no dataset do artigo: a AUC média do LightGBM é 0,817 contra 0,765 do LApredict (+0,052, contra +0,035 no artigo), e o MCC sobe de 0,259 para 0,410. O LightGBM ganha em 12 dos 13 projetos. A maior vantagem é no hive (+0,118) e no cassandra (+0,101), e a única derrota é no zookeeper (−0,018), o menor projeto, com 168 commits de teste. Em Popt e Recall@20%, como no dataset do artigo, as árvores ganham em 10 a 11 projetos, mas por pouco (+0,011 a +0,029), e o veredito é empate (p ≥ 0,13 depois do Holm). Um cuidado: em 12 dos 13 projetos (todos menos o ignite) a taxa de defeitos no teste é menor que no treino (no hadoop, 23% no treino e 3% no teste), porque os commits mais recentes ainda tiveram pouco tempo para ter um defeito encontrado e ligado a eles. Isso afeta os dois modelos igualmente, mas deixa o F1 e o MCC mais baixos do que seriam com rótulos completos.

**O LApredict é frágil a commits gigantes, mas isso não muda a conclusão:** num teste controlado, bastam poucos commits enormes sem defeito no treino para o coeficiente do `la` ficar negativo e o LApredict inverter a ordem. Foram 1 commit de 100 mil linhas no jdt, 5 no go e no platform e 10 no qt, no openstack e no gerrit. Nos dados reais, isso aconteceu só nas 6 janelas do openstack até 2015. Não aconteceu em nenhum dos 18 casos do dataset do artigo, cujo treino do WP só tem 2 commits com mais de 20 mil linhas (no go), nem nos 13 projetos do ApacheJIT. A correção é simples: com `log(1 + la)` ou com o posto do `la`, o coeficiente fica positivo em todos os casos reais e mesmo com 100 commits gigantes injetados. O teto no percentil 99 resiste menos, porque falha quando os gigantes passam de 1% do treino (50 no jdt e 100 no platform). Porém, uma versão robusta não deixa o LApredict mais perto das árvores. Com uma feature só, a AUC depende apenas do sinal do coeficiente, porque a ordem dos commits é a do próprio `la`. Por isso, quando o original não inverte, as quatro versões têm a mesma AUC: 0,725 no dataset do artigo e 0,765 no ApacheJIT. A versão robusta só conserta os 6 pares invertidos, e a AUC média nas janelas passa de 0,685 para 0,728. Contra o LightGBM, todas as versões continuam perdendo, nos três datasets: em 11 dos 12 pares do artigo, em 63 dos 66 semestres e em 12 dos 13 projetos do ApacheJIT (p ≤ 0,004 depois do Holm, com Cliff's delta grande na AUC). Na prática, quem for usar o LApredict deveria aplicar o `log(1 + la)`, que não custa nada e evita a inversão, mas a vantagem das árvores continua a mesma.

**Rótulos melhores no go não mudam a conclusão:** o go é o projeto em que o primeiro passo do SZZ dos autores é mais fraco, porque qualquer `#N` da mensagem conta como correção. Para testar o efeito disso, o SZZ foi refeito nos 17.908 commits do WP do go encontrados nos repositórios (94%). A implementação foi validada primeiro: imitando o critério dos autores (B-SZZ com qualquer `#N`), ela recupera 99,3% dos commits com defeito originais e concorda com os rótulos originais em 93% dos commits (kappa de 0,86), marcando um pouco mais de commits como defeito (48% contra 42%). Contando só as correções de bugs reais, com `Fixes #N` numa issue fechada como resolvida, que não seja proposta, pedido de feature, dúvida nem documentação, a taxa de defeitos cai de 42% para 27,5%. Dos defeitos originais, só 59% continuam, e o kappa com a original cai para 0,58. Com os filtros do SZZ refinado (sem mudanças de espaço, comentários e testes, e sem candidatos posteriores à abertura da issue), a taxa cai para 15,8%, com só 36% dos defeitos originais (kappa de 0,38). Ou seja, boa parte dos defeitos do go no dataset vem de referências que não são bugs, como era a suspeita. Mesmo assim, a conclusão se mantém: o LightGBM supera o LApredict em todas as rotulagens e em todas as 5 seeds, com +0,040 de AUC na original, +0,049 na B-SZZ com qualquer `#N`, +0,034 na B-SZZ só com bugs e +0,030 no SZZ refinado. A vantagem diminui um pouco com rótulos mais rigorosos, mas não some. As AUCs dos dois modelos mudam pouco (de 0,692 a 0,707 no LApredict e de 0,726 a 0,748 no LightGBM), e o PR-AUC cai porque há menos defeitos. Isso concorda com Fan et al. (2019), citado no artigo, que acharam pouco impacto das versões do SZZ na AUC. A versão refinada é uma aproximação do AG-SZZ: tem os filtros dele, mas não o grafo de anotação, que rastreia as linhas através de refatorações. O AG-SZZ completo, o MA-SZZ, o R-SZZ, o L-SZZ e o LLM4SZZ, que pedem o PySZZ ou um LLM e muito mais tempo de execução, ficaram para a #70.

| Modelo | Encoder | AUC | PR-AUC | F1 | MCC | Popt |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | — (só Kamei) | 0,750 | 0,481 | 0,489 | 0,296 | 0,882 |
| LightGBM | ordinal | 0,749 | 0,480 | 0,488 | 0,298 | 0,882 |
| LightGBM | one-hot | 0,749 | 0,481 | 0,489 | 0,297 | 0,882 |
| LightGBM | target encoding | 0,749 | 0,479 | 0,490 | 0,300 | 0,882 |
| LightGBM | seno/cosseno | 0,750 | 0,478 | 0,487 | 0,295 | 0,883 |
| LR-JIT | — (só Kamei) | 0,678 | 0,420 | 0,449 | 0,214 | 0,869 |
| LR-JIT | ordinal | 0,677 | 0,419 | 0,452 | 0,209 | 0,869 |
| LR-JIT | one-hot | 0,674 | 0,416 | 0,445 | 0,200 | 0,870 |
| LR-JIT | target encoding | 0,675 | 0,417 | 0,446 | 0,202 | 0,870 |
| LR-JIT | seno/cosseno | 0,675 | 0,417 | 0,444 | 0,198 | 0,870 |

Média das seeds 0 a 4 nos 6 projetos, em WP e CP. A taxa de defeitos por dia da semana está em `results/metrics/defeitos_por_dia.csv`, e os testes completos em `results/metrics/testes_encoders.csv`.

![Encoders das features de tempo](results/figures/encoders.png)

As tabelas completas, os testes estatísticos e as limitações estão em [`results/comparacao.md`](results/comparacao.md).

## Fluxo de desenvolvimento

```text
Issue → Branch → Commits → Pull Request → Code Review → Approval → Merge
```

1. Toda alteração de código deve estar associada a uma Issue.
2. Cada atividade é desenvolvida em uma branch própria, sem commits diretos na `main`.
3. Toda alteração entra na `main` por Pull Request, com `Closes #numero_da_issue` na descrição quando concluir a atividade.
4. Todo PR precisa de pelo menos uma aprovação de outro integrante antes do merge. O autor não aprova o próprio PR.
5. Cada integrante usa sua própria conta do GitHub e faz seus próprios commits.

## Referência

Zhengran Zeng, Yuqun Zhang, Haotian Zhang e Lingming Zhang. *Deep Just-in-Time Defect Prediction: How Far Are We?* ISSTA 2021. https://dl.acm.org/doi/10.1145/3460319.3464819

Sobre a divisão cronológica:

- Davide Falessi, Jacky Huang, Likhita Narayana, Jennifer Fong Thai e Burak Turhan. *On the need of preserving order of data when validating within-project defect classifiers.* Empirical Software Engineering, 2020. https://doi.org/10.1007/s10664-020-09868-x
- Liyan Song e Leandro L. Minku. *A Procedure to Continuously Evaluate Predictive Performance of Just-In-Time Software Defect Prediction Models During Software Development.* IEEE Transactions on Software Engineering, 2023.