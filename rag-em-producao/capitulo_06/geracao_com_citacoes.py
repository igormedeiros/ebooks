# capitulo_06/geracao_com_citacoes.py
"""Geracao com citacoes: responder com fonte e saber dizer nao sei.

Este capitulo troca o gabarito do capitulo 2 por uma geracao com
regras explicitas: cada frase da resposta precisa de uma citacao,
a citacao precisa apontar para um trecho recuperado, e quando
nenhum trecho sustenta a pergunta o sistema recusa, em vez de
inventar.

Nao ha chamada de LLM aqui. Nenhuma chave de API foi usada. A
geracao e um gabarito deterministico sobre os trechos recuperados,
e o prompt em PROMPT_CITACOES e o prompt que voce enviaria a um
modelo de linguagem, com as mesmas regras de citacao e recusa.
Quando voce ligar um modelo de verdade, a validacao em
validar_resposta continua igual, porque ela olha a resposta e as
fontes, e nao quem escreveu a resposta.

A recusa usa duas travas juntas, e o motivo aparece no capitulo:
a distancia do capitulo 2 sozinha deixa passar a pergunta sobre
o frete, com distancia 0.96, e a segunda trava, de palavras em
comum com a pergunta, e que barra essa resposta.

Python 3.12. Versoes fixadas em requirements.txt.
"""

import re
import unicodedata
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


PROMPT_CITACOES = """Responda a pergunta usando apenas o contexto abaixo.

Regras:
1. Cada frase da resposta precisa terminar com uma citacao [n].
2. A citacao [n] precisa apontar para um dos trechos numerados.
3. Se o contexto nao contem a resposta, responda exatamente: "Nao encontrei nos documentos indexados uma resposta para essa pergunta."
4. Nao use conhecimento fora do contexto.

Contexto:
{contexto}

Pergunta: {pergunta}

Resposta:"""

DOCUMENTOS = [
    {
        "fonte": "doc_reembolso.txt",
        "texto": "O prazo de reembolso e de 15 dias corridos apos "
        "a aprovacao do pedido. O valor volta para o mesmo "
        "cartao usado na compra.",
    },
    {
        "fonte": "doc_central_ajuda.txt",
        "texto": "Pedidos de reembolso aprovados entram na fila "
        "de pagamento em ate 15 dias corridos.",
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
    "Qual e o prazo de reembolso e o que o plano Premium inclui?",
    "A loja abre aos domingos?",
    "Qual e o valor do frete para Vicosa?",
]

# Distancia maxima para aceitar um trecho, mesma do capitulo 2.
LIMITE_DISTANCIA = 1.0

# Minimo de palavras em comum entre pergunta e trecho para o
# trecho sustentar uma resposta. Uma palavra so nao basta: a
# pergunta sobre o frete compartilha "valor" com o documento de
# reembolso, e responder a partir dai seria inventar.
MINIMO_EM_COMUM = 2

RECUSA = (
    "Nao encontrei nos documentos indexados uma resposta "
    "para essa pergunta."
)

STOPWORDS = {
    "qual", "quais", "para", "pelo", "pela", "como", "onde",
    "quando", "quem", "isso", "esta", "este", "essa", "esse",
    "seus", "suas", "sobre", "entre", "apos",
}


def sem_acento(texto):
    """Remove acentos para comparar palavras sem depender deles."""
    normalizado = unicodedata.normalize("NFKD", texto)
    return normalizado.encode("ascii", "ignore").decode("ascii")


def palavras_chave(texto):
    """Palavras de conteudo da frase, sem stopwords e sem acento."""
    palavras = re.findall(r"[a-z]+", sem_acento(texto).lower())
    return {p for p in palavras if len(p) >= 4 and p not in STOPWORDS}


def frases(texto):
    """Divide o trecho em frases, com o ponto final incluido."""
    return [parte.strip() + "." for parte in texto.split(".") if parte.strip()]


def trechos_que_sustentam(pergunta, achados):
    """Trechos que passam nas duas travas: distancia e palavras.

    Um trecho so sustenta a pergunta quando esta perto o bastante
    e compartilha pelo menos MINIMO_EM_COMUM palavras de conteudo
    com ela. A lista volta na ordem da recuperacao, e o numero de
    cada trecho e a sua citacao.
    """
    chaves = palavras_chave(pergunta)
    sustentam = []
    for pos, (doc, distancia) in enumerate(achados, start=1):
        if distancia > LIMITE_DISTANCIA:
            continue
        em_comum = chaves & palavras_chave(doc.page_content)
        if len(em_comum) >= MINIMO_EM_COMUM:
            sustentam.append((pos, doc, distancia, em_comum))
    return sustentam


def validar_resposta(frases_resposta, total_trechos):
    """Confere se cada frase tem citacao valida.

    A citacao precisa existir, apontar para um trecho recuperado
    e fechar a frase. Frase sem citacao, ou citacao para trecho
    que nao veio na recuperacao, reprova a resposta inteira.
    """
    if not frases_resposta:
        return False
    for frase in frases_resposta:
        citacoes = [int(n) for n in re.findall(r"\[(\d+)\]", frase)]
        if len(citacoes) != 1:
            return False
        if citacoes[0] < 1 or citacoes[0] > total_trechos:
            return False
        if not frase.rstrip().endswith(f"[{citacoes[0]}]"):
            return False
    return True


def gerar_resposta(pergunta, achados):
    """Gabarito de geracao: frases dos trechos, com citacao.

    Monta a resposta com ate duas frases tiradas dos trechos que
    sustentam a pergunta, cada uma com a sua citacao. Se nenhum
    trecho sustenta a pergunta, ou se a validacao reprova a
    resposta, devolve a recusa, sem fonte.
    """
    sustentam = trechos_que_sustentam(pergunta, achados)
    if not sustentam:
        return RECUSA, []
    chaves = palavras_chave(pergunta)
    frases_resposta = []
    fontes_usadas = []
    for pos, doc, _distancia, _em_comum in sustentam:
        for frase in frases(doc.page_content):
            if len(frases_resposta) >= 2:
                break
            if chaves & palavras_chave(frase):
                frases_resposta.append(f"{frase} [{pos}]")
                if pos not in fontes_usadas:
                    fontes_usadas.append(pos)
        if len(frases_resposta) >= 2:
            break
    if not validar_resposta(frases_resposta, len(achados)):
        return RECUSA, []
    return " ".join(frases_resposta), fontes_usadas


def montar_prompt(pergunta, achados):
    """Monta o prompt de citacoes com os trechos numerados."""
    linhas = []
    for pos, (doc, _distancia) in enumerate(achados, start=1):
        linhas.append(f"[{pos}] {doc.metadata['fonte']}: {doc.page_content}")
    contexto = "\n".join(linhas)
    return PROMPT_CITACOES.format(contexto=contexto, pergunta=pergunta)


def main():
    pasta = Path(__file__).resolve().parent
    indice = Chroma(
        collection_name="citacoes",
        embedding_function=EmbeddingsLocais(),
        persist_directory=str(pasta / "indice_citacoes"),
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

    print("Gerador: gabarito deterministico, sem chamada de LLM.")
    print("Prompt: montado em PROMPT_CITACOES, com citacao e recusa.")
    print()
    print("Prompt usado (pergunta 1):")
    primeiros = indice.similarity_search_with_score(PERGUNTAS[0], k=3)
    print(montar_prompt(PERGUNTAS[0], primeiros))

    respondidas = 0
    recusas = 0
    for pergunta in PERGUNTAS:
        print()
        print(f"Pergunta: {pergunta}")
        achados = indice.similarity_search_with_score(pergunta, k=3)
        for pos, (doc, distancia) in enumerate(achados, start=1):
            fonte = doc.metadata["fonte"]
            print(f"Trecho [{pos}] ({fonte}, distancia {distancia:.2f}): "
                  f"{doc.page_content}")
        texto, fontes = gerar_resposta(pergunta, achados)
        print(f"Resposta: {texto}")
        if fontes:
            nomes = [achados[pos - 1][0].metadata["fonte"] for pos in fontes]
            print(f"Fontes: {nomes}")
            respondidas += 1
        else:
            print("Fontes: nenhuma.")
            recusas += 1

    print()
    print(f"Estado: documentos=4, perguntas={len(PERGUNTAS)}, "
          f"respondidas={respondidas}, recusas={recusas}, "
          f"indice=./indice_citacoes")


if __name__ == "__main__":
    main()
