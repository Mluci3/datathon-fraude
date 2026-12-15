"""
Modelos usados como juiz na avaliação (RAGAS e LLM-as-Judge).

O agente responde com o Gemini 3.5 Flash-Lite. Julgar com o mesmo modelo tende a favorecer respostas
no estilo dele (viés de autoavaliação), então os scripts aceitam um juiz de outra família:

- gemini: o mesmo modelo do agente, Gemini 3.5 Flash-Lite (juiz das Runs 4 a 7, pedido como
  gemini-2.5-flash e redirecionado pelo Google; a Run 3, de abril, usou o 2.5 Flash de fato)
- claude: Claude, da Anthropic (modelo em JUDGE_CLAUDE_MODEL; padrão claude-sonnet-5-5)

Com --rejulgar, as mesmas respostas são avaliadas por outro juiz sem chamar o agente de novo.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

JUIZES = ("gemini", "claude")
GEMINI_MODEL = "gemini-3.5-flash-lite"  # o mesmo de src/agent/react_agent.py
CLAUDE_MODEL_PADRAO = "claude-sonnet-5-5"


def nome_do_modelo(juiz: str) -> str:
    """Identificador do modelo, para registrar nos resultados."""
    if juiz == "gemini":
        return GEMINI_MODEL
    if juiz == "claude":
        return os.getenv("JUDGE_CLAUDE_MODEL", CLAUDE_MODEL_PADRAO)
    raise ValueError(f"Juiz desconhecido: {juiz}. Opções: {', '.join(JUIZES)}")


def criar_juiz(juiz: str) -> BaseChatModel:
    """Cria o modelo de chat do juiz escolhido."""
    modelo = nome_do_modelo(juiz)

    if juiz == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=modelo,
            temperature=0.0,
            api_key=os.getenv("GOOGLE_API_KEY"),
        )

    from langchain_anthropic import ChatAnthropic

    class ChatAnthropicSemTemperatura(ChatAnthropic):
        """
        Os modelos Claude atuais recusam `temperature` fora do padrão (o langchain-anthropic barra
        antes do envio e a API devolve HTTP 400), e o RAGAS ajusta esse atributo antes de cada chamada.
        O atributo é zerado antes de montar a requisição; o juiz roda com o padrão do modelo.
        """

        def _get_request_payload(self, *args: Any, **kwargs: Any) -> dict:
            self.temperature = None
            payload = super()._get_request_payload(*args, **kwargs)
            payload.pop("temperature", None)
            return payload

    # Sem fallback para outro modelo em caso de recusa: o juiz precisa ser o mesmo em todas as
    # perguntas. Uma recusa vira erro na pergunta e aparece no resultado (NaN no RAGAS, nota 0 no juiz).
    return ChatAnthropicSemTemperatura(
        model=modelo,
        max_tokens=16000,
        output_config={"effort": "high"},
    )  # a chave vem de ANTHROPIC_API_KEY (carregada do .env pelos scripts)


def claude_terminou(response: Any) -> bool:
    """
    Verificador de resposta completa para o RAGAS com o Claude. O padrão do RAGAS só reconhece os
    motivos de parada da OpenAI e da Vertex e descartava toda resposta do Claude (NaN nas métricas).
    Completa: end_turn ou stop_sequence. Incompleta: max_tokens ou refusal (a métrica vira NaN).
    """
    completos = {"end_turn", "stop_sequence"}
    motivos = []
    for g in response.flatten():
        geracao = g.generations[0][0]
        info = dict(geracao.generation_info or {})
        mensagem = getattr(geracao, "message", None)
        if mensagem is not None:
            info.update(mensagem.response_metadata or {})
        motivos.append(info.get("stop_reason") or info.get("finish_reason"))
    return all(m in completos for m in motivos)
