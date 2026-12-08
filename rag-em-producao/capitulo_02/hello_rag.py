# capitulo_02/hello_rag.py
"""Hello world de um RAG: documento, indice, pergunta e resposta com fonte.

As 5 pecas do pipeline aparecem aqui de forma minima: ingestao,
indice, recuperacao, geracao e avaliacao. A geracao deste hello
world e um gabarito: ele devolve a primeira frase do trecho
recuperado, com a fonte. A chamada ao modelo de linguagem, com
prompt e citacao, entra no capitulo 6.

Embeddings locais, modelo all-MiniLM-L6-v2, baixado na primeira
execucao (cerca de 80 MB) e guardado em cache. Nenhuma chave de API.

Python 3.12. Versoes fixadas em requirements.txt.
"""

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

PERGUNTA = "Qual e o prazo de reembolso?"

# Distancia maxima para aceitar um trecho. Acima disso, o sistema
# responde que nao sabe, em vez de citar um trecho qualquer.
LIMITE_DISTANCIA = 1.0


def responder(trecho, fonte):
    """Gabarito de geracao: primeira frase do trecho, com a fonte."""
    primeira_frase = trecho.split(".")[0].strip() + "."
    return primeira_frase, fonte


def main():
    pasta = Path(__file__).resolve().parent
    indice = Chroma(
        collection_name="hello_rag",
        embedding_function=EmbeddingsLocais(),
        persist_directory=str(pasta / "indice_hello"),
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

    print(f"Pergunta: {PERGUNTA}")
    achados = indice.similarity_search_with_score(PERGUNTA, k=2)
    for doc, distancia in achados:
        fonte = doc.metadata["fonte"]
        print(f"Trecho ({fonte}, distancia {distancia:.2f}): "
              f"{doc.page_content}")

    melhor, distancia = achados[0]
    if distancia > LIMITE_DISTANCIA:
        print("Resposta: Nao sei responder com os documentos indexados.")
        print("Fonte: nenhuma.")
    else:
        texto, fonte = responder(melhor.page_content, melhor.metadata["fonte"])
        print(f"Resposta: {texto}")
        print(f"Fonte: {fonte}")

    fontes = [doc.metadata["fonte"] for doc, _ in achados]
    print(f"Estado: documentos=3, trechos={fontes}, "
          f"indice=./indice_hello")


if __name__ == "__main__":
    main()
