# capitulo_04/embeddings.py
"""Embeddings e busca vetorial: do texto ao vetor.

O script pega 10 trechos em portugues, do mesmo manual ficticio
de atendimento dos capitulos 2 e 3, transforma cada trecho em um
vetor, guarda os vetores no Chroma e responde 5 perguntas medindo
recall@k, que e a fracao de perguntas cujo trecho certo aparece
entre os k vizinhos mais proximos.

O que o script mostra, em ordem:
1. a dimensao do vetor e os 5 primeiros numeros de um deles,
   para a geometria deixar de ser abstracao;
2. a similaridade de cosseno entre uma pergunta e cada trecho,
   com o ranking dos 5 mais proximos;
3. a mesma busca feita pelo Chroma, com distancia;
4. recall@1 e recall@3 nas 5 perguntas, com gabarito escrito
   a mao, porque medir sem gabarito e palpite.

Embeddings locais, modelo all-MiniLM-L6-v2, baixado na primeira
execucao (cerca de 80 MB) e guardado em cache. Nenhuma chave de
API, nenhum dado real. Os trechos sao ficticios.

Python 3.12. Versoes fixadas em requirements.txt.
"""

from pathlib import Path

import numpy as np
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


TRECHOS = [
    {
        "id": "doc_reembolso",
        "texto": "O prazo de reembolso e de 15 dias corridos apos "
        "a aprovacao do pedido.",
    },
    {
        "id": "doc_senha",
        "texto": "A senha deve ter no minimo 12 caracteres, com "
        "pelo menos uma letra e um numero.",
    },
    {
        "id": "doc_plano",
        "texto": "O plano Premium inclui suporte 24h por chat e "
        "telefone, sem custo adicional.",
    },
    {
        "id": "doc_troca_plano",
        "texto": "A troca de plano vale a partir do proximo ciclo "
        "de cobranca.",
    },
    {
        "id": "doc_cartao",
        "texto": "O valor do reembolso volta para o mesmo cartao "
        "usado na compra.",
    },
    {
        "id": "doc_horario",
        "texto": "O suporte responde em ate 1 hora em dias uteis.",
    },
    {
        "id": "doc_nova_senha",
        "texto": "O cliente pode pedir uma nova senha pelo "
        "aplicativo, sem falar com o suporte.",
    },
    {
        "id": "doc_fatura",
        "texto": "O valor proporcional da troca de plano aparece "
        "na fatura seguinte.",
    },
    {
        "id": "doc_cancelamento",
        "texto": "Se o cartao foi cancelado, o valor vai para a "
        "conta indicada pelo cliente no formulario de reembolso.",
    },
    {
        "id": "doc_atendimento",
        "texto": "O atendimento presencial acontece de segunda a "
        "sexta, das 9h as 18h.",
    },
]

# Pergunta, trecho certo. O gabarito foi escrito a mao, lendo os
# 10 trechos, e e ele que permite medir recall@k sem palpite.
PERGUNTAS = [
    ("Qual e o prazo de reembolso?", "doc_reembolso"),
    ("Quantos caracteres precisa ter a senha?", "doc_senha"),
    ("O plano Premium tem suporte por telefone?", "doc_plano"),
    ("Quando vale a troca de plano?", "doc_troca_plano"),
    ("Para onde vai o dinheiro se o cartao foi cancelado?",
     "doc_cancelamento"),
]

PERGUNTA_DESTAQUE = "Qual e o prazo de reembolso?"


def cosseno(vetor_a, vetor_b):
    """Similaridade de cosseno entre dois vetores.

    E o cosseno do angulo entre eles: 1.0 para vetores na mesma
    direcao, 0.0 para vetores perpendiculares, -1.0 para vetores
    em direcoes opostas. Vetor normalizado tem norma 1.0, e ai
    o cosseno vira um produto escalar simples.
    """
    a = np.array(vetor_a, dtype=float)
    b = np.array(vetor_b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def recall_em_k(indice, perguntas, k):
    """Fracao de perguntas cujo trecho certo esta entre os k vizinhos."""
    acertos = 0
    for pergunta, esperado in perguntas:
        achados = indice.similarity_search(pergunta, k=k)
        fontes = [doc.metadata["fonte"] for doc in achados]
        certo = esperado in fontes
        acertos += int(certo)
        print(f"  k={k} pergunta: {pergunta}")
        print(f"    esperado: {esperado}, vizinhos: {fontes}, "
              f"acertou: {certo}")
    return acertos / len(perguntas)


def main():
    pasta = Path(__file__).resolve().parent
    modelo = EmbeddingsLocais()

    textos = [trecho["texto"] for trecho in TRECHOS]
    vetores = modelo.embed_documents(textos)
    vetor_pergunta = modelo.embed_query(PERGUNTA_DESTAQUE)

    print(f"Trechos indexados: {len(TRECHOS)}")
    print(f"Dimensao do vetor: {len(vetores[0])}")
    print(f"Modelo: all-MiniLM-L6-v2, local, sem chave de API.")
    primeiro = [round(float(valor), 3) for valor in vetores[0][:5]]
    print(f"doc_reembolso, 5 primeiros numeros: {primeiro}")
    print(f"Norma do vetor doc_reembolso: "
          f"{np.linalg.norm(vetores[0]):.3f}")
    print()

    print(f"Pergunta: {PERGUNTA_DESTAQUE}")
    print("Similaridade de cosseno, pergunta contra cada trecho:")
    pontos = []
    for trecho, vetor in zip(TRECHOS, vetores):
        pontos.append((cosseno(vetor_pergunta, vetor), trecho["id"]))
    pontos.sort(reverse=True)
    for posicao, (valor, fonte) in enumerate(pontos[:5], start=1):
        print(f"  {posicao}. {fonte}: {valor:.3f}")
    mais_perto = pontos[0][1]
    mais_longe = pontos[-1][1]
    print(f"Mais proximo: {mais_perto}, "
          f"mais distante: {mais_longe}.")
    print()

    indice = Chroma(
        collection_name="embeddings_cap04",
        embedding_function=modelo,
        persist_directory=str(pasta / "indice_cap04"),
    )
    existentes = indice.get()["ids"]
    if existentes:
        print(f"Indice: reutilizado, {len(existentes)} documentos.")
    else:
        docs = [
            Document(
                page_content=trecho["texto"],
                metadata={"fonte": trecho["id"]},
            )
            for trecho in TRECHOS
        ]
        indice.add_documents(docs)
        print(f"Indice: criado agora, {len(docs)} documentos indexados.")
    print()

    print("Busca no Chroma, k=3, mesma pergunta:")
    achados = indice.similarity_search_with_score(PERGUNTA_DESTAQUE, k=3)
    for doc, distancia in achados:
        print(f"  {doc.metadata['fonte']}, distancia {distancia:.3f}: "
              f"{doc.page_content}")
    print()

    print("Recall@k, 5 perguntas com gabarito escrito a mao:")
    recall_1 = recall_em_k(indice, PERGUNTAS, k=1)
    recall_3 = recall_em_k(indice, PERGUNTAS, k=3)
    print(f"recall@1: {recall_1:.2f} ({int(recall_1 * 5)}/5)")
    print(f"recall@3: {recall_3:.2f} ({int(recall_3 * 5)}/5)")
    print(f"Estado: trechos=10, perguntas=5, dimensao=384, "
          f"modelo=all-MiniLM-L6-v2, indice=./indice_cap04")


if __name__ == "__main__":
    main()
