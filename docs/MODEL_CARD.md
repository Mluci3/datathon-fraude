# Model Card — fraud-detector-champion

**Versão do modelo:** v3  
**Data:** Abril de 2026, revisado em dezembro de 2026  
**Autora:** Maria L F de Araujo — Turma 6MLET, FIAP/PosTech  
**Repositório:** github.com/Mluci3/datathon-fraude  
**Registro:** MLflow Model Registry — `fraud-detector-champion` versão 3, com a tag `stage=production` (o projeto usa tags; as versões não têm stage do MLflow)

---

## 1. Descrição do Modelo

O **fraud-detector-champion** é um modelo de classificação binária treinado para detecção de transações financeiras fraudulentas. Utiliza o algoritmo **XGBoost (Gradient Boosted Trees)** e é o modelo campeão da plataforma `datathon-fraude`, marcado como produção (tag `stage=production`) no MLflow Model Registry após superar o challenger MLP PyTorch em AUC, precision e F1, com o mesmo recall.

### 1.1 Objetivo

Dado o vetor de features de uma transação financeira, o modelo retorna:
- **Fraud score:** probabilidade de fraude no intervalo [0.0, 1.0]
- **Label binário:** `1` (fraude) ou `0` (legítima), com threshold padrão de 0.5

### 1.2 Caso de Uso Pretendido

| Dimensão | Descrição |
|---|---|
| **Uso primário** | Scoring de transações em pipeline de prevenção a fraudes |
| **Usuários pretendidos** | Sistemas automatizados de alerta + analistas de fraude |
| **Contexto de uso** | Ferramenta de apoio à decisão — não substitui revisão humana |

### 1.3 Casos de Uso Fora do Escopo

- Decisões autônomas de bloqueio ou aprovação de transações sem revisão humana
- Aplicação em dados com distribuição significativamente diferente do dataset `enriched-v2`
- Avaliação de crédito ou scoring de perfil de cliente (modelo treinado exclusivamente para detecção de fraude transacional)
- Produção em ambiente com dados reais sem revisão da conformidade LGPD

---

## 2. Dados de Treinamento

| Campo | Valor |
|---|---|
| **Dataset** | enriched-v2 |
| **Tipo** | Dados sintéticos — gerados para o desafio Datathon Fase 05 |
| **Versionamento** | Pipeline DVC (`dvc.yaml`); hashes de dados e modelo no `dvc.lock` |
| **PII** | Sem dados pessoais reais (dataset sintético) e sem identificadores diretos (nome, CPF, e-mail, telefone). Há pseudônimos (`customer_id`, `device_id`, `terminal_id`) e quasi-identificadores (cidade, horário, saldo), que com dados reais seriam dados pessoais pela LGPD — ver [LGPD_PLAN](LGPD_PLAN.md), seção 2 |
| **Armazenamento** | Não versionado no Git nem em DVC remote: gerado de forma determinística por `make pipeline` (seed 42) |

### 2.1 Características do Dataset

O dataset `enriched-v2` é a versão enriquecida do dataset base, com features de dispositivo, risco de IP e velocidade. 10.000 transações, 2% de fraude (200), seed 42. A geração está em `src/data/synthetic_generator.py` e as features derivadas em `src/features/feature_engineering.py` (seção 3.2).

---

## 3. Features do Modelo

### 3.1 Feature Importance (XGBoost — gain)

| Feature | Importância | Interpretação |
|---|---|---|
| `time_since_last_txn_min` | **0.9367** | Tempo em minutos desde a última transação do cliente — feature dominante |
| `ip_risk_score` | 0.0417 | Score de risco do IP de origem da transação |
| `velocity_24h` | 0.0055 | Número de transações do cliente nas últimas 24 horas |
| `distance_from_home` | 0.0044 | Distância geográfica em relação ao endereço cadastrado do cliente |

> **Nota sobre a feature dominante:** `time_since_last_txn_min` concentra 93,67% da importância do modelo. Isso indica que o padrão temporal entre transações é o sinal mais forte de fraude no dataset `enriched-v2`. Esta concentração é esperada em dados sintéticos onde padrões temporais são gerados com separabilidade alta. Em produção com dados reais, recomenda-se monitorar a estabilidade desta feature via PSI (Population Stability Index).

### 3.2 Engenharia de Features

As features comportamentais — incluindo as quatro mais importantes (`time_since_last_txn_min`, `ip_risk_score`, `velocity_24h`, `distance_from_home`) — **não são calculadas**: o gerador sintético as sorteia diretamente, com distribuições diferentes para fraude e legítima (por exemplo, `time_since_last_txn_min` ~ normal com média de 480 min nas legítimas e 15 min nas fraudes). Por isso as classes ficam tão separáveis.

`src/features/feature_engineering.py` valida o schema de entrada com Pandera e calcula as features derivadas:

- `amount_ratio` = `amount` / `avg_amount_30d`
- `is_night` = hora entre 22h e 6h
- `high_velocity` = `velocity_1h` > 3
- `is_online`, `is_credit` e `merchant_category_encoded` = codificação de canal, tipo de cartão e categoria
- `is_urgent` = dispositivo novo e menos de 30 min desde a última transação

Com dados reais, `time_since_last_txn_min`, `velocity_24h` e `distance_from_home` precisariam ser calculadas a partir do histórico do cliente, e `ip_risk_score` viria de uma base de reputação de IPs.

---

## 4. Métricas de Performance

### 4.1 Resultados — fraud-detector-champion v3

| Métrica | Valor |
|---|---|
| **AUC-ROC** | 1.0000 |
| **Recall** | 1.0000 |
| **F1-Score** | 0.9877 |
| **Precision** | 0.9756 |

> AUC calculada sobre a probabilidade prevista (`predict_proba`). Versões anteriores desta documentação informavam 0.9997, valor obtido aplicando a AUC sobre a predição binária (0/1), o que a subestima. Recalculado em 06/12/2026 com `models/champion_v3.joblib` na mesma divisão de teste (20%, `random_state=42`, estratificada: 2.000 transações, 40 fraudes); precision, recall e F1 conferem com os valores documentados.

### 4.2 Decisão sobre o Threshold

O threshold de classificação é o padrão de **0.5**, sem ajuste. O treino favorece o recall dando peso à classe minoritária (`scale_pos_weight=49`, a razão entre as classes); o Recall 1.0 em si vem principalmente da separabilidade dos dados sintéticos. A preferência por recall em vez de precision é uma decisão de negócio: no contexto de prevenção a fraudes, o custo de um **falso negativo** (fraude não detectada = prejuízo financeiro real) é significativamente maior que o custo de um **falso positivo** (transação legítima bloqueada = atrito com o cliente, reversível).

Esta decisão está registrada no [`DATATHON_GAPS_E_DECISOES_v3.md`](DATATHON_GAPS_E_DECISOES_v3.md) como escolha de critério de negócio sob gap do enunciado.

### 4.3 Comparação com Baseline

Runs do experimento `datathon-fraude` no MLflow:

| Run (nome no MLflow) | Algoritmo | Features | AUC-ROC | Precision | Recall | F1 | Run ID | Status |
|---|---|---|---|---|---|---|---|---|
| mlp-challenger | MLP PyTorch | 9 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | `4af5efe2fc3e438c898f6a007940ac49` | Descartado |
| mlp-challenger-v2 | MLP PyTorch | 9 | 0.9903 | 0.5128 | 1.0000 | 0.6780 | `ce640719a86a4a8aa7df2cc83e29f276` | Challenger (`fraud-detector-challenger` v1) |
| xgboost-champion | XGBoost | 9 | 0.9870 | 0.9512 | 0.9750 | 0.9630 | `9723e431e03e48c0bcdf48541ebb70b0` | Superado (champion v1) |
| xgboost-champion-v2 | XGBoost | 12 | 0.9622 | 0.9737 | 0.9250 | 0.9487 | `8ba5fa1325e8437c8d2e9ad59a5b17e7` | Superado (champion v2) |
| **xgboost-champion-v2** | **XGBoost** | **17** | **1.0000** | **0.9756** | **1.0000** | **0.9877** | **`fe09a6fca4ef499f86ba57cda879d8fe`** | **Produção (champion v3)** |

> O run do champion v3 se chama `xgboost-champion-v2` no MLflow (mesmo nome do run do v2); a versão do Model Registry é o que os distingue. Exceto o champion v3, as AUCs foram registradas pelos scripts de treino da época, que calculavam a AUC sobre a predição binária (0/1) — por isso o `mlp-challenger` aparece com exatamente 0.5000. Os scripts foram corrigidos para usar a probabilidade; só o champion v3 foi reavaliado (seção 4.1). No MLflow, a métrica `auc` do run do v3 mantém o valor original (0.9997) como histórico; a tag `auc` da versão 3 no Model Registry foi atualizada para 1.0000, com a tag `auc_nota` explicando a mudança.
>
> Versões anteriores deste documento listavam uma linha "xgboost-champion-v2 (enriched), AUC 0.9997" com o Run ID `8ba5fa13`, que não corresponde a esse run (AUC 0.9622), e atribuíam ao `mlp-challenger` o Run ID do `xgboost-champion`. A tabela acima foi conferida com o MLflow em 07/12/2026.

---

## 5. Análise de Fairness

### 5.1 Metodologia

A análise de fairness foi conduzida avaliando a distribuição dos fraud scores por `merchant_category`, utilizada como proxy de possível viés socioeconômico ou geográfico (categorias de merchant podem correlacionar com perfil de renda ou região do cliente).

### 5.2 Critério de Fairness

O critério adotado é que o **Recall não deve variar significativamente entre segmentos de `merchant_category`** — ou seja, o modelo não deve ser sistematicamente pior em detectar fraudes em determinadas categorias de estabelecimento.

### 5.3 Resultados

| Segmento (`merchant_category`) | N° Fraudes | Recall | Precision | Observação |
|---|---|---|---|---|
| alimentacao | 20 | 1.0000 | 1.0000 | ✅ Sem disparidade |
| educacao | 12 | 1.0000 | 0.9231 | ✅ Sem disparidade |
| entretenimento | 62 | 1.0000 | 1.0000 | ✅ Sem disparidade |
| saude | 13 | 1.0000 | 1.0000 | ✅ Sem disparidade |
| transporte | 18 | 1.0000 | 1.0000 | ✅ Sem disparidade |
| varejo | 75 | 1.0000 | 1.0000 | ✅ Sem disparidade |

**Conclusão:** Recall 1.0 em todas as 6 categorias de merchant: neste dataset sintético, não se observa disparidade de recall entre categorias de estabelecimento. A categoria `educacao` apresenta Precision ligeiramente menor (0.9231), indicando alguns falsos positivos nesse segmento, sem impacto no Recall. Isso não comprova ausência de viés: com recall global 1.0, o recall por segmento não tem como variar (ver a ressalva abaixo), e a análise cobre só `merchant_category`.

**Conjunto avaliado:** a tabela acima foi calculada por `notebooks/run_eda.py` sobre o **dataset inteiro** (10.000 transações), do qual 80% foi usado no treino. Recalculada em 07/12/2026 só no conjunto de teste (2.000 transações, 40 fraudes):

| Segmento | N° Fraudes (teste) | Recall | Precision |
|---|---|---|---|
| alimentacao | 9 | 1.0000 | 1.0000 |
| educacao | 3 | 1.0000 | 0.7500 |
| entretenimento | 8 | 1.0000 | 1.0000 |
| saude | 3 | 1.0000 | 1.0000 |
| transporte | 5 | 1.0000 | 1.0000 |
| varejo | 12 | 1.0000 | 1.0000 |

O recall continua 1.0 em todas as categorias; com 3 a 12 fraudes por segmento, as diferenças de precision não têm significância estatística.

**Ressalva (dados sintéticos):** como o recall global é 1.0 em dados sintéticos de alta separabilidade (ver seção 6 — Limitações), o recall por segmento também é 1.0, o que torna esta análise de disparidade pouco discriminativa. Em dados reais, com recall < 1.0, a fairness deve ser reavaliada por segmento, incluindo precision e taxa de falsos positivos por categoria.

---

## 6. Limitações Conhecidas

### 6.1 Limitações do Modelo

- **Dominância de uma única feature:** `time_since_last_txn_min` representa 93,67% da importância. O modelo é altamente dependente da qualidade e disponibilidade desta feature em inferência. Ausência ou atraso no cálculo desta feature degrada severamente a performance.

- **Dataset sintético:** O modelo foi treinado exclusivamente em dados sintéticos. A generalização para dados reais não foi validada e deve ser avaliada cuidadosamente antes de qualquer uso em produção real.

- **Distribuição estática:** Não há garantia de que padrões aprendidos no `enriched-v2` reflitam padrões reais de fraude, que evoluem ao longo do tempo (concept drift). O sistema de monitoramento com Evidently/PSI deve ser ativado em qualquer deploy real.

### 6.2 Limitações de Escopo

- O modelo classifica transações individualmente, sem modelagem de sequências de transações ou grafos de relacionamento entre contas.
- Não há suporte a explicações contrafactuais ("o que mudaria para esta transação ser legítima").

---

## 7. Explicabilidade

### 7.1 Feature Importance Global

Importância nativa do XGBoost (gain, `feature_importances_` do modelo), a mesma da seção 3.1. Aparece no gráfico `docs/eda_feature_importance.png` (gerado por `notebooks/run_eda.py`) e na resposta da `explain_prediction_tool`; não é registrada como artefato no MLflow.

### 7.2 Explicação por Predição

A tool `explain_prediction_tool` do agente roda a inferência num subprocess e retorna o score da transação, as 4 features de maior importância **global** do modelo (`feature_importances_` do XGBoost) e os valores dessas features na transação. A importância é a mesma para todas as transações: não é uma atribuição por transação. Para isso, ver 7.3.

### 7.3 SHAP

A atribuição por transação (valores SHAP via `TreeExplainer`) está em `src/models/explainer.py`, fora do agente. O script explica duas transações de exemplo com o champion v3 carregado do Model Registry (precisa do MLflow no ar):

```bash
python src/models/explainer.py
```

Para outra transação, a função `explain_prediction(transaction, model)` recebe o dicionário da transação e o modelo.

---

## 8. Registro e Rastreabilidade

| Campo | Valor |
|---|---|
| **MLflow Experiment** | `datathon-fraude` |
| **Run ID (v3 — Production)** | `fe09a6fca4ef499f86ba57cda879d8fe` |
| **Run ID (v2)** | `8ba5fa1325e8437c8d2e9ad59a5b17e7` |
| **Run ID (v1)** | `9723e431e03e48c0bcdf48541ebb70b0` |
| **Model Registry** | `fraud-detector-champion`, versão 3, tag `stage=production` (sem stage do MLflow). As versões 1 e 2 têm `stage=archived` desde 07/12/2026; antes, as três tinham `stage=production`, o que fazia o agente listar a AUC das três como "em produção" |
| **Dataset versão** | enriched-v2 (o run registra o nome da versão; os hashes estão no `dvc.lock`) |
| **Artefatos registrados** | modelo (flavor sklearn), métricas e parâmetros; nenhum outro artefato |
| **Reprodução** | `make pipeline` gera `models/champion_v3.joblib` com predições idênticas às do modelo v3 do registry (conferido em 06/12/2026) |

---

## 9. Instruções de Uso

### 9.1 Carregamento via MLflow

As versões não têm stage do MLflow (o projeto usa a tag `stage`), então o modelo é carregado pelo número da versão. O flavor sklearn dá acesso ao `predict_proba`:

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5001")
model = mlflow.sklearn.load_model("models:/fraud-detector-champion/3")
score = model.predict_proba(transaction_df)[:, 1]
```

### 9.2 Carregamento via joblib (usado pela API e pelo agente)

```python
import joblib

model = joblib.load("models/champion_v3.joblib")
score = model.predict_proba(transaction_df)[:, 1]
```

### 9.3 Requisitos de Ambiente

Python 3.11, dependências de `pyproject.toml` (`pip install -e ".[dev]"`) e comandos executados a partir da raiz do projeto.

---

## 10. Histórico de Versões

| Versão | Data | Run ID | Descrição |
|---|---|---|---|
| v1 | Abril/2026 | `9723e431e03e48c0bcdf48541ebb70b0` | xgboost-champion, dataset base (9 features) — AUC 0.987, Recall 0.975 |
| v2 | Abril/2026 | `8ba5fa1325e8437c8d2e9ad59a5b17e7` | xgboost-champion-v2 com 12 features — AUC 0.9622, Recall 0.925 |
| v3 | Abril/2026 | `fe09a6fca4ef499f86ba57cda879d8fe` | Champion — dataset enriched-v2 (17 features), Recall 1.0, marcado como produção. AUC 1.0000 (recalculada em 12/2026) |
