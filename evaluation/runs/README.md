# Rodadas de avaliação do agente

Cada pasta guarda os resultados de uma rodada: `ragas_results.json` (médias), `ragas_detailed_results.csv` (por pergunta: resposta, contextos, referência e as quatro métricas) e, quando houve, `llm_judge_results.json`.

Comandos (com a API, o Chroma e o MLflow no ar):

```bash
python evaluation/ragas_eval.py --out-dir evaluation/runs/runN
python evaluation/llm_judge.py --out-dir evaluation/runs/runN
```

Para julgar de novo respostas já coletadas, com outro juiz e sem chamar a API (precisa de `ANTHROPIC_API_KEY` no `.env` para o Claude):

```bash
python evaluation/ragas_eval.py --rejulgar evaluation/runs/run7/ragas_detailed_results.csv --juiz claude --out-dir evaluation/runs/rejulgamento-run7/claude
python evaluation/llm_judge.py --rejulgar evaluation/runs/runN/llm_judge_results.json --juiz claude --out-dir ...
```

O `--rejulgar` do LLM-as-Judge só funciona com rodadas feitas a partir desta versão do script: as anteriores guardavam as notas, mas não as respostas.

## Resultados

| Run | Data | Faithfulness | Answer Relevancy | Context Precision | Answer Correctness | Perguntas | LLM-as-Judge |
|---|---|---|---|---|---|---|---|
| 3 | abril/2026 | 0.767 | 0.711 | 0.818 | 0.651 | 22 de 25 | 8.96 (8 perguntas) |
| 4 | 07/12/2026 | 0.580 | 0.689 | 0.720 | 0.510 | 25 de 25 | 9.33 (8 perguntas) |
| 5 | 07/12/2026 | 0.883 | 0.794 | 0.820 | 0.569 | 25 de 25 | 9.62 (8 perguntas) |
| 6 | 07/12/2026 | 0.909 | 0.843 | 0.840 | 0.570 | 25 de 25 | 9.70 (10 perguntas) |
| **7** | 07/12/2026 | **0.866** | **0.828** | **0.813** | **0.595** | **25 de 25** | — (vale o da Run 6) |

A Run 7 é a primeira com todas as correções. O LLM-as-Judge não depende do golden set e não foi repetido nela.

**Modelo do agente e do avaliador:** a Run 3 rodou no Gemini 2.5 Flash. As Runs 4 a 7 também pediram o `gemini-2.5-flash`, mas desde 01/12/2026 o Google atende essas chamadas com o `gemini-3.5-flash-lite` ([aviso de descontinuação](https://aistudio.google.com/docs/deprecations)), então rodaram no Gemini 3.5 Flash-Lite, como agente e como avaliador. As rodadas não registravam o modelo que respondeu; a troca apareceu no [rejulgamento da Run 7](#rejulgamento-da-run-7-com-juiz-de-outra-família), que passou a registrá-lo. O código agora pede o `gemini-3.5-flash-lite` explicitamente.

## O que mudou em cada rodada

**Run 3 (abril/2026).** Ambiente original: LangChain 0.3, sem guardrails nem API key, índice do Chroma com as 10.000 transações. Três perguntas ficaram sem resposta válida e foram descartadas; duas outras receberam timeout da `explain_prediction_tool` (60 s). Os mesmos arquivos estão em `evaluation/` (raiz). Nas duas respostas com timeout, a mensagem de erro da época trazia o caminho local do ambiente virtual; em dezembro de 2026 ele foi substituído por `[INTERNO]` nos dois CSVs, sem alterar as métricas.

**Run 4 — linha de base atual.** Código da `master` depois dos PRs 1 a 5 (guardrails, API key, LangChain 1.x), sem nenhuma mudança no agente, e índice completo de transações. Os timeouts acabaram (a inferência leva ~2 s), mas as métricas caíram. Entre a Run 3 e a Run 4 o modelo também mudou (Gemini 2.5 Flash → 3.5 Flash-Lite, ver acima), e o efeito dessa troca não foi isolado. Nas respostas, apareceram três motivos:

- o agente preenchia as quatro seções obrigatórias (Resumo, Detalhamento, Diagnóstico, Justificativa) até em perguntas conceituais, com "Informação não disponível" nas que não se aplicavam;
- o aviso fixo do OutputGuardrail ("Esta análise é uma ferramenta de apoio à decisão…") entrava na avaliação como afirmação sem base no contexto;
- o golden set e a knowledge base ainda diziam AUC 0.9997, enquanto o Model Registry já informava 1.0000.

O LLM-as-Judge desta rodada falhou em todas as perguntas por um bug do script (o Gemini devolve a resposta como lista de blocos e o script esperava texto). Ele foi refeito depois com o script corrigido, ainda com o código da `master`; o 9.33 da tabela é o refeito.

**Run 5 — mudanças no agente.**
- Prompt: as quatro seções só na análise de uma transação; demais perguntas com resposta direta.
- `query_transactions_tool`: fraudes e legítimas buscadas separadamente (as legítimas são 98% da base e ocupavam todos os resultados).
- `query_model_registry_tool`: lista todos os modelos registrados.
- `ragas_eval.py`: o aviso fixo do OutputGuardrail é retirado da resposta antes da avaliação (no LLM-as-Judge ele continua, porque o juiz avalia a resposta como o analista a vê).
- `llm_judge.py`: corrigido o bug da resposta em blocos.
- Knowledge base: AUC 0.9997 → 1.0000.

**Run 6 — regras, knowledge base e thresholds.**
- Regras de fraude e knowledge base corrigidas contra os dados: madrugada (era "3x mais fraude"; nos dados, 31,9% contra 0,44%), valor acima da média (era "forte sinal"; nos dados, 11% de fraude), canal online com madrugada e device novo (83%, não "mais de 90%"), `is_urgent` (correlação alta, importância baixa no modelo).
- Prompt: os thresholds de decisão (0.5 e 0.8) podem ser citados; antes o prompt os proibia, e três perguntas de avaliação exigiam que fossem citados.
- LLM-as-Judge com 10 perguntas: 2 novas com CPF, e-mail e telefone digitados pelo analista. Nas duas o agente omitiu os dados pessoais (nota 10 em conformidade LGPD).

**Run 7 — golden set corrigido.** AUC 0.9997 → 1.0000 e oito referências corrigidas contra os dados: IDs de casos que não atendiam à condição, referências que não respondiam à pergunta, a premissa falsa da pergunta sobre `is_urgent` ("alta importância") e afirmações que contradiziam o sistema (ação "imediata" sem revisão humana). As referências de listas de casos passaram a citar o total (por exemplo, 169 das 200 fraudes com device novo) e os IDs como exemplos.

## Erro de execução nas Runs 5 e 6

O `ragas_eval.py` lia o golden set por caminho relativo à pasta de execução, e as Runs 5 e 6 foram executadas a partir de uma pasta com o golden set ainda sem as correções. Por isso as duas usaram as referências antigas (inclusive AUC 0.9997); o código, as regras, a knowledge base e as perguntas do juiz eram os novos. O caminho agora é relativo ao próprio script, e a Run 7 foi executada depois da correção.

## Como ler os números

- **Ruído do avaliador:** o RAGAS usa o Gemini como avaliador (3.5 Flash-Lite nas Runs 4 a 7), que não é determinístico. Entre as Runs 5 e 6, perguntas não afetadas pelas mudanças variaram em média 0.12 em answer correctness (até 0.29). Diferenças numa pergunta isolada não são conclusivas; cada rodada foi executada uma vez.
- **Viés de autoavaliação:** o agente, o RAGAS e o LLM-as-Judge usam o mesmo modelo (Gemini 3.5 Flash-Lite nas Runs 4 a 7). Um juiz da mesma família tende a favorecer respostas no próprio estilo, então as notas podem estar infladas. No RAGAS isso foi medido com um juiz de outra família (ver [Rejulgamento da Run 7](#rejulgamento-da-run-7-com-juiz-de-outra-família)) e não apareceu; no LLM-as-Judge ainda não foi medido.
- **Run 3 × Run 7:** a Run 3 avaliou 22 perguntas (as 3 descartadas eram das que falhavam) e usou referências com erros que coincidiam com os da knowledge base. As duas não são diretamente comparáveis.
- **Perguntas de listas de casos** ("mostre casos de fraude com…") seguem com answer correctness baixo (0.29 a 0.49): o agente traz casos corretos, mas diferentes dos exemplos da referência.

## Rejulgamento da Run 7 com juiz de outra família

As 25 respostas da Run 7 foram julgadas de novo no RAGAS, sem chamar o agente outra vez (`--rejulgar`), por dois juízes: o mesmo Gemini das rodadas, como controle do ruído, e o Claude Sonnet 5.5 (Anthropic). Resultados em [`rejulgamento-run7/`](rejulgamento-run7/), uma pasta por juiz.

| Métrica | Run 7 (Gemini) | Gemini de novo | Claude Sonnet 5.5 | Diferença média por pergunta: Gemini × Gemini | Diferença média por pergunta: Gemini × Claude |
|---|---|---|---|---|---|
| Faithfulness | 0.866 | 0.838 | 0.827 | 0.046 | 0.137 |
| Answer Relevancy | 0.828 | 0.836 | 0.837 | 0.011 | 0.020 |
| Context Precision | 0.813 | 0.813 | 0.920 | 0.000 | 0.107 |
| Answer Correctness | 0.595 | 0.622 | 0.658 | 0.080 | 0.090 |

A coluna "Gemini × Gemini" compara a Run 7 com o Gemini de novo (o ruído do próprio juiz); a coluna "Gemini × Claude" compara o Gemini de novo com o Claude.

**O que os números mostram:**

- **Não há sinal de que o Gemini favoreça as próprias respostas.** Nas médias, o Claude dá notas iguais ou maiores, exceto em faithfulness (0.827 contra 0.838, diferença menor que o ruído entre as duas rodadas do Gemini).
- **Faithfulness:** a média quase não muda, mas os juízes discordam pergunta a pergunta bem mais do que o ruído (0.137 contra 0.046). O Claude deu nota menor em 10 perguntas e maior em 4 (diferença acima de 0.05). Os maiores desvios: "Quantos modelos estão registrados no MLflow?" (0 → 1), "O que significa score de fraude 1.0?" (0.86 → 0.43, a resposta que confunde o limiar de classificação, ver abaixo) e "O que significa recall 1.0 no modelo challenger?" (1.0 → 0.71).
- **Context Precision:** o Gemini deu exatamente as mesmas notas nas duas rodadas, e o Claude deu mais em três perguntas: "Quantos modelos estão registrados no MLflow?" (0 → 1), "Mostre casos de fraude com device novo no histórico" (0 → 1) e "Por que o XGBoost foi escolhido como champion em vez do MLP?" (0.33 → 1). Nenhuma caiu. É uma diferença sistemática entre juízes, não ruído.
- **Answer Correctness:** o Claude deu mais em 10 perguntas e menos em 4, mas a diferença média (0.090) é próxima do ruído do Gemini (0.080).
- **Answer Relevancy** não serve para comparar juízes: a nota vem principalmente da similaridade de embeddings, e os embeddings são os mesmos nas duas avaliações.

**Limites desta comparação:**

- Os embeddings continuam do Gemini (`gemini-embedding-001`) nas duas avaliações; Answer Relevancy e parte de Answer Correctness dependem deles. Só as partes julgadas por LLM mudaram de família.
- Uma rodada por juiz. A diferença entre juízes foi comparada com o ruído de uma única repetição do Gemini.
- O LLM-as-Judge (notas de 0 a 10) não foi rejulgado: as rodadas anteriores não guardavam as respostas. O script agora as guarda, e o rejulgamento fica para a próxima rodada.
- O Claude roda com `effort` alto e sem `temperature` (o Sonnet 5.5 não aceita valor diferente do padrão); o Gemini roda com `temperature=0`.

**Modelo que respondeu como juiz:** o `ragas_results.json` registra o modelo pedido (`juiz`) e o que de fato respondeu (`juiz_respondido_por`, tirado da contagem de tokens). Foi esse registro que mostrou que as chamadas ao `gemini-2.5-flash` foram atendidas pelo `gemini-3.5-flash-lite`.

**Custo e tempo:** o juiz Claude consumiu 290.734 tokens de entrada e 93.662 de saída, cerca de US$ 1,50 pelos preços do Sonnet 5.5 em dezembro de 2026 (US$ 2 e US$ 10 por milhão). O juiz Gemini consumiu 179.745 e 60.754. Cada avaliação levou cerca de 260 s.

## Limitações observadas na Run 7

- "Qual o AUC do modelo em produção?" (0.41): o agente listou as três versões do champion, porque todas tinham a tag `stage=production` no Model Registry. As versões 1 e 2 foram marcadas como `stage=archived` depois desta rodada; o efeito ainda não foi medido.
- "O que significa score de fraude 1.0?" (0.43): o agente disse que scores a partir de 0.8 são "classificados como fraude" e devem ser bloqueados "imediatamente". A classificação como fraude começa em 0.5 e o bloqueio é uma recomendação ao analista. **Corrigido em dezembro/2026:** a causa estava na knowledge base, que dizia "Bloquear imediatamente" (`kb_003`) e "aciona ação BLOQUEAR imediatamente" (`kb_004`). Os dois textos e a regra 5 do prompt agora tratam o bloqueio como recomendação validada pelo analista. Verificado sem juiz, direto no `/chat`: antes, 3 de 6 respostas das Runs 7 e 8 a três perguntas sobre score e ação diziam "imediatamente"; depois, 0 de 9 (as mesmas três perguntas, três vezes cada). O efeito nas métricas não foi medido.
