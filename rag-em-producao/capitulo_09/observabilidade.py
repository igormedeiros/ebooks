# capitulo_09/observabilidade.py
"""Observabilidade de um RAG: tempo por etapa, tokens e custo.

O mesmo RAG minimo do capitulo 2, com um cronometro em cada etapa.
Cada pergunta vira um trace: recuperacao, reranking e geracao, com
tempo, tokens e custo estimado. O trace e guardado num arquivo
JSONL, um registro por pergunta, so com metadados: tempos, fontes,
contagens e custo. Pergunta e resposta nao vao para o arquivo, e
esse e o ponto: o trace mostra o caminho, nao o conteudo. Em
producao, nunca registre dado pessoal ou documento clinico no log.

A geracao aqui continua sendo o gabarito do capitulo 2, que devolve
a primeira frase do trecho, com a fonte. A chamada ao modelo de
linguagem entra no capitulo 6. Por isso o tempo de geracao sai
quase zero neste script: o que voce mede aqui e o custo real do
seu pipeline local, e o metodo e o mesmo quando a geracao passa
a ser uma chamada de API.

Custo: os precos unitarios abaixo sao PREMISSAS DO EXEMPLO, com
data, e nao sao precos de ninguem. Preco de API muda por trimestre
(lacuna L2 do research bundle). O capitulo ensina a calcular, nao
a decorar: troque as premissas pelos valores da pagina oficial do
provedor na data da leitura e o resto da conta continua igual.

Embeddings locais, modelo all-MiniLM-L6-v2, baixado na primeira
execucao (cerca de 80 MB) e guardado em cache. Nenhuma chave de API.

Python 3.12. Versoes fixadas em requirements.txt.
"""

import json
import math
import time
from datetime import datetime
from pathlib import Path

from chromadb.utils import embedding_functions
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class EmbeddingsLocais(Embeddings):
    """Adapta a funcao de embedding padrao do Chroma para o LangChain."""

    def __init__(self):
        self.funcao = embedding_functions.DefaultEmbeddingFunction()

    def embed_documents(self, textos):
        return self.funcao(textos)

    def embed_query(self, texto):
        return self.funcao([texto])[0]


DOCUMENTOS = [
    {
        "fonte": "doc_reembolso.txt",
        "texto": "O prazo de reembolso e de 15 dias corridos apos "
        "a aprovacao do pedido. O valor volta para o mesmo "
        "cartao usado na compra.",
    },
    {
        "fonte": "doc_senha.txt",
        "texto": "A senha deve ter no minimo 12 caracteres, com "
        "pelo menos uma letra e um numero. Senhas expiradas nao "
        "podem ser reutilizadas.",
    },
    {
        "fonte": "doc_plano.txt",
        "texto": "O plano Premium inclui suporte 24h por chat e "
        "telefone, sem custo adicional. O suporte responde em "
        "ate 1 hora em dias uteis.",
    },
]

PERGUNTAS = [
    {"texto": "Qual e o prazo de reembolso?", "k": 2},
    {
        "texto": "O que o plano Premium inclui e quais sao as "
        "regras da senha?",
        "k": 5,
    },
]

# Premissas de preco do exemplo, em dolar, com data. Nao sao precos:
# confira os valores na pagina oficial do provedor na data da
# leitura e troque aqui. A conta nao muda, so os numeros de entrada.
PREMISSAS = {
    "data": "2026-12-07",
    "embedding_usd_por_milhao_tokens": 0.02,
    "geracao_entrada_usd_por_milhao_tokens": 5.00,
    "geracao_saida_usd_por_milhao_tokens": 15.00,
    "reranking_usd_por_mil_requisicoes": 2.00,
}

PERGUNTAS_POR_DIA = 1000
DIAS_POR_MES = 30


def estimar_tokens(texto):
    """Estima tokens como 1 token a cada 4 caracteres, arredondado.

    E uma estimativa, nao uma contagem exata do tokenizador do
    modelo. Para a conta de custo do exemplo, ela basta, e o
    capitulo mostra onde trocar pela contagem real da API.
    """
    return max(1, math.ceil(len(texto) / 4))


def reranquear(pergunta, achados):
    """Reranking local e simples: ordena por palavras em comum.

    Conta quantas palavras da pergunta aparecem em cada trecho e
    devolve os trechos nessa ordem. Nao e um modelo de reranking,
    e um gabarito deterministico para o trace mostrar a etapa.
    """
    palavras = set(pergunta.lower().split())

    def pontos(item):
        doc, _ = item
        texto = doc.page_content.lower()
        return sum(1 for palavra in palavras if palavra in texto)

    return sorted(achados, key=pontos, reverse=True)


def responder(trecho, fonte):
    """Gabarito de geracao: primeira frase do trecho, com a fonte."""
    primeira_frase = trecho.split(".")[0].strip() + "."
    return primeira_frase, fonte


def calcular_custo(tokens_pergunta, tokens_contexto, tokens_resposta):
    """Custo estimado da pergunta, a partir das premissas."""
    custo_embedding = (
        tokens_pergunta
        * PREMISSAS["embedding_usd_por_milhao_tokens"]
        / 1_000_000
    )
    custo_geracao = (
        tokens_contexto
        * PREMISSAS["geracao_entrada_usd_por_milhao_tokens"]
        / 1_000_000
        + tokens_resposta
        * PREMISSAS["geracao_saida_usd_por_milhao_tokens"]
        / 1_000_000
    )
    custo_reranking = (
        PREMISSAS["reranking_usd_por_mil_requisicoes"] / 1_000
    )
    return {
        "embedding": custo_embedding,
        "geracao": custo_geracao,
        "reranking": custo_reranking,
        "total": custo_embedding + custo_geracao + custo_reranking,
    }


def executar_pergunta(indice, pergunta, k, arquivo_trace):
    """Roda uma pergunta com cronometro por etapa e registra o trace."""
    inicio = time.perf_counter()
    achados = indice.similarity_search_with_score(pergunta, k=k)
    tempo_recuperacao = time.perf_counter() - inicio

    inicio = time.perf_counter()
    ordenados = reranquear(pergunta, achados)
    tempo_reranking = time.perf_counter() - inicio

    inicio = time.perf_counter()
    melhor, _ = ordenados[0]
    resposta, fonte = responder(
        melhor.page_content, melhor.metadata["fonte"]
    )
    tempo_geracao = time.perf_counter() - inicio

    tokens_pergunta = estimar_tokens(pergunta)
    tokens_contexto = sum(
        estimar_tokens(doc.page_content) for doc, _ in achados
    )
    tokens_resposta = estimar_tokens(resposta)
    custo = calcular_custo(
        tokens_pergunta, tokens_contexto, tokens_resposta
    )
    tempo_total = tempo_recuperacao + tempo_reranking + tempo_geracao

    print(f"Pergunta: {pergunta}")
    print(f"  recuperacao  {tempo_recuperacao:6.2f} s   "
          f"{len(achados)} trechos, {tokens_contexto} tokens de contexto")
    print(f"  reranking    {tempo_reranking:6.2f} s   "
          f"{len(ordenados)} trechos reordenados")
    print(f"  geracao      {tempo_geracao:6.2f} s   "
          f"{tokens_resposta} tokens de resposta")
    print(f"  total        {tempo_total:6.2f} s   "
          f"custo estimado US$ {custo['total']:.4f} "
          f"(premissas do exemplo, {PREMISSAS['data']})")
    print(f"Resposta: {resposta}")
    print(f"Fonte: {fonte}")
    print()

    registro = {
        "quando": datetime.now().isoformat(timespec="seconds"),
        "k": k,
        "etapas_segundos": {
            "recuperacao": round(tempo_recuperacao, 3),
            "reranking": round(tempo_reranking, 3),
            "geracao": round(tempo_geracao, 3),
        },
        "total_segundos": round(tempo_total, 3),
        "trechos": len(achados),
        "fontes": [doc.metadata["fonte"] for doc, _ in achados],
        "tokens": {
            "pergunta": tokens_pergunta,
            "contexto": tokens_contexto,
            "resposta": tokens_resposta,
        },
        "custo_estimado_usd": round(custo["total"], 6),
        "premissas_data": PREMISSAS["data"],
    }
    with open(arquivo_trace, "a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
    return custo["total"], tempo_total


def main():
    pasta = Path(__file__).resolve().parent
    arquivo_trace = (
        pasta / f"trace_{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    )

    inicio = time.perf_counter()
    indice = Chroma(
        collection_name="observabilidade",
        embedding_function=EmbeddingsLocais(),
        persist_directory=str(pasta / "indice_observabilidade"),
    )
    existentes = indice.get()["ids"]
    if existentes:
        print(f"Indice: reutilizado, {len(existentes)} documentos.")
    else:
        docs = [
            Document(page_content=d["texto"], metadata={"fonte": d["fonte"]})
            for d in DOCUMENTOS
        ]
        indice.add_documents(docs)
        print(f"Indice: criado agora, {len(docs)} documentos indexados.")
    # A primeira chamada de embedding carrega o modelo. Medir aqui
    # separa esse custo unico do tempo de cada pergunta.
    indice.similarity_search("aquecimento", k=1)
    print(f"Modelo de embeddings: carregado em "
          f"{time.perf_counter() - inicio:.2f} s "
          f"(custo unico por processo).")
    print()

    custos = []
    tempos = []
    for pergunta in PERGUNTAS:
        custo, tempo = executar_pergunta(
            indice, pergunta["texto"], pergunta["k"], arquivo_trace
        )
        custos.append(custo)
        tempos.append(tempo)

    custo_medio = sum(custos) / len(custos)
    tempo_medio = sum(tempos) / len(tempos)
    custo_dia = custo_medio * PERGUNTAS_POR_DIA
    custo_mes = custo_dia * DIAS_POR_MES
    print("Tabela de custo e latencia (valores medidos, premissas "
          f"de {PREMISSAS['data']}):")
    print(f"  perguntas medidas: {len(PERGUNTAS)}")
    print(f"  latencia media por pergunta: {tempo_medio:.2f} s")
    print(f"  custo medio por pergunta: US$ {custo_medio:.4f}")
    print(f"  custo com {PERGUNTAS_POR_DIA} perguntas por dia: "
          f"US$ {custo_dia:.2f} por dia, US$ {custo_mes:.2f} por mes")
    print(f"Trace guardado em: {arquivo_trace.name}")


if __name__ == "__main__":
    main()
