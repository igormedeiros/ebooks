# capitulo_09/exercicio_6/main.py
# LangGraph explícito: um grafo mínimo, sem LLM, para ver o fluxo de estados.
# O capítulo 9 promete LangGraph explícito no título; este exercício mostra
# o grafo de verdade, com nós, arestas e estado tipado. Roda sem nenhuma
# chave de API, só com o pacote langgraph.
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class Estado(TypedDict):
    pergunta: str
    resposta: str
    tentativas: int


def validar(state: Estado) -> Estado:
    pergunta = state["pergunta"].strip()
    if not pergunta:
        raise ValueError("A pergunta não pode estar vazia.")
    return {**state, "pergunta": pergunta, "tentativas": state["tentativas"] + 1}


def responder(state: Estado) -> Estado:
    return {**state, "resposta": f"Resposta para: {state['pergunta']}"}


grafo = StateGraph(Estado)
grafo.add_node("validar", validar)
grafo.add_node("responder", responder)
grafo.add_edge(START, "validar")
grafo.add_edge("validar", "responder")
grafo.add_edge("responder", END)
app = grafo.compile()


def main():
    resultado = app.invoke({"pergunta": "Quais são os horários de funcionamento?", "resposta": "", "tentativas": 0})
    print(resultado["resposta"])
    print(f"Tentativas: {resultado['tentativas']}")


if __name__ == "__main__":
    main()
