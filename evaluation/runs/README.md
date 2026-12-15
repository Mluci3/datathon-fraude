# Rodadas de avaliação do agente

Cada pasta guarda os resultados de uma rodada: `ragas_results.json` (médias), `ragas_detailed_results.csv` (por pergunta: resposta, contextos, referência e as quatro métricas) e, quando houve, `llm_judge_results.json`.

Comandos (com a API, o Chroma e o MLflow no ar):

```bash
python evaluation/ragas_eval.py --out-dir evaluation/runs/runN
python evaluation/llm_judge.py --out-dir evaluation/runs/runN
```

## Resultados

| Run | Data | Faithfulness | Answer Relevancy | Context Precision | Answer Correctness | Perguntas | LLM-as-Judge |
|---|---|---|---|---|---|---|---|
| 3 | abril/2026 | 0.767 | 0.711 | 0.818 | 0.651 | 22 de 25 | 8.96 (8 perguntas) |
| 4 | 07/12/2026 | 0.580 | 0.689 | 0.720 | 0.510 | 25 de 25 | 9.33 (8 perguntas) |
| 5 | 07/12/2026 | 0.883 | 0.794 | 0.820 | 0.569 | 25 de 25 | 9.62 (8 perguntas) |
| 6 | 07/12/2026 | 0.909 | 0.843 | 0.840 | 0.570 | 25 de 25 | 9.70 (10 perguntas) |
| **7** | 07/12/2026 | **0.866** | **0.828** | **0.813** | **0.595** | **25 de 25** | — (vale o da Run 6) |

A Run 7 é a primeira com todas as correções. O LLM-as-Judge não depende do golden set e não foi repetido nela.

## O que mudou em cada rodada

**Run 3 (abril/2026).** Ambiente original: LangChain 0.3, sem guardrails nem API key, índice do Chroma com as 10.000 transações. Três perguntas ficaram sem resposta válida e foram descartadas; duas outras receberam timeout da `explain_prediction_tool` (60 s). Os mesmos arquivos estão em `evaluation/` (raiz). Nas duas respostas com timeout, a mensagem de erro da época trazia o caminho local do ambiente virtual; em dezembro de 2026 ele foi substituído por `[INTERNO]` nos dois CSVs, sem alterar as métricas.

**Run 4 — linha de base atual.** Código da `master` depois dos PRs 1 a 5 (guardrails, API key, LangChain 1.x), sem nenhuma mudança no agente, e índice completo de transações. Os timeouts acabaram (a inferência leva ~2 s), mas as métricas caíram, por três motivos encontrados nas respostas:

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

- **Ruído do avaliador:** o RAGAS usa o Gemini 2.5 Flash como avaliador, que não é determinístico. Entre as Runs 5 e 6, perguntas não afetadas pelas mudanças variaram em média 0.12 em answer correctness (até 0.29). Diferenças numa pergunta isolada não são conclusivas; cada rodada foi executada uma vez.
- **Viés de autoavaliação:** o agente, o RAGAS e o LLM-as-Judge usam o mesmo modelo (Gemini 2.5 Flash). Um juiz da mesma família tende a favorecer respostas no próprio estilo, então as notas podem estar infladas. A comparação entre rodadas é menos afetada, porque o juiz é o mesmo em todas, mas os valores absolutos precisam ser confirmados com um juiz de outra família, julgando as mesmas respostas.
- **Run 3 × Run 7:** a Run 3 avaliou 22 perguntas (as 3 descartadas eram das que falhavam) e usou referências com erros que coincidiam com os da knowledge base. As duas não são diretamente comparáveis.
- **Perguntas de listas de casos** ("mostre casos de fraude com…") seguem com answer correctness baixo (0.29 a 0.49): o agente traz casos corretos, mas diferentes dos exemplos da referência.

## Limitações observadas na Run 7

- "Qual o AUC do modelo em produção?" (0.41): o agente listou as três versões do champion, porque todas tinham a tag `stage=production` no Model Registry. As versões 1 e 2 foram marcadas como `stage=archived` depois desta rodada; o efeito ainda não foi medido.
- "O que significa score de fraude 1.0?" (0.43): o agente disse que scores a partir de 0.8 são "classificados como fraude" e devem ser bloqueados "imediatamente". A classificação como fraude começa em 0.5 e o bloqueio é uma recomendação ao analista.
