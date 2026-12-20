"""
Testes do módulo de juízes da avaliação (evaluation/juizes.py) e da leitura de rodadas anteriores
para o --rejulgar (evaluation/ragas_eval.py). Nenhum teste chama API.
"""

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from evaluation.juizes import CLAUDE_MODEL_PADRAO, claude_terminou, criar_juiz, nome_do_modelo


def _resultado(*stop_reasons: str) -> LLMResult:
    return LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="ok", response_metadata={"stop_reason": motivo}))] for motivo in stop_reasons]
    )


def test_nome_do_modelo_padrao_e_override(monkeypatch):
    monkeypatch.delenv("JUDGE_CLAUDE_MODEL", raising=False)
    assert nome_do_modelo("gemini") == "gemini-3.5-flash-lite"
    assert nome_do_modelo("claude") == CLAUDE_MODEL_PADRAO
    monkeypatch.setenv("JUDGE_CLAUDE_MODEL", "claude-opus-5-5")
    assert nome_do_modelo("claude") == "claude-opus-5-5"


def test_juiz_gemini_e_o_mesmo_modelo_do_agente():
    from src.agent.react_agent import GEMINI_MODEL

    assert nome_do_modelo("gemini") == GEMINI_MODEL


def test_juiz_desconhecido():
    with pytest.raises(ValueError):
        nome_do_modelo("gpt")


@pytest.mark.parametrize(
    "motivos, esperado",
    [
        (("end_turn",), True),
        (("stop_sequence",), True),
        (("end_turn", "end_turn"), True),
        (("max_tokens",), False),
        (("refusal",), False),
        (("end_turn", "max_tokens"), False),
    ],
)
def test_claude_terminou(motivos, esperado):
    assert claude_terminou(_resultado(*motivos)) is esperado


def test_claude_terminou_sem_motivo_de_parada_conta_como_incompleta():
    resultado = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]])
    assert claude_terminou(resultado) is False


def test_juiz_claude_nao_envia_temperature(monkeypatch):
    # O RAGAS ajusta o atributo temperature antes das chamadas; os modelos Claude atuais recusam o parâmetro.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-de-teste")
    juiz = criar_juiz("claude")
    juiz.temperature = 0.01
    payload = juiz._get_request_payload("pergunta")
    assert "temperature" not in payload
    assert payload["model"] == nome_do_modelo("claude")
    assert payload["output_config"] == {"effort": "high"}


def test_carregar_amostras_de_rodada_anterior(tmp_path):
    from evaluation.ragas_eval import carregar_amostras

    csv = tmp_path / "ragas_detailed_results.csv"
    pd.DataFrame(
        [
            {"user_input": "P1", "retrieved_contexts": str(["ctx a", "ctx b"]), "response": "R1", "reference": "G1"},
            {"user_input": "P2", "retrieved_contexts": str(["ctx c"]), "response": "R2", "reference": "G2"},
        ]
    ).to_csv(csv, index=False)

    amostras = carregar_amostras(str(csv))
    assert [a.user_input for a in amostras] == ["P1", "P2"]
    assert amostras[0].retrieved_contexts == ["ctx a", "ctx b"]
    assert amostras[1].reference == "G2"
    assert len(carregar_amostras(str(csv), limite=1)) == 1


def test_llm_judge_carrega_respostas_salvas(tmp_path):
    import json

    from evaluation.llm_judge import carregar_respostas

    com_respostas = tmp_path / "com.json"
    com_respostas.write_text(
        json.dumps(
            {
                "detalhes": [
                    {"question": "P1", "response": "R1"},
                    {"question": "P2", "response": ""},
                ]
            }
        )
    )
    assert carregar_respostas(str(com_respostas)) == {"P1": "R1"}

    # Rodadas anteriores à Run 8 guardavam só as notas
    so_notas = tmp_path / "so_notas.json"
    so_notas.write_text(json.dumps({"detalhes": [{"category": "1", "evaluation": {}}]}))
    with pytest.raises(SystemExit):
        carregar_respostas(str(so_notas))
