# capitulo_03/chunking.py
"""Compara 3 estrategias de chunking no mesmo documento.

O documento e um manual ficticio de atendimento, com 3 secoes:
reembolso, senhas e planos. Nenhum dado real e usado.

Estrategias:
1. fixa: cortes de 300 caracteres, sem olhar para frase ou paragrafo.
2. recursiva: RecursiveCharacterTextSplitter, 300 caracteres com
   overlap de 60, respeitando paragrafo, linha e frase, nessa ordem.
3. secao: uma secao por chunk, com titulo e paragrafo juntos.
   Cada chunk comeca no cabecalho "Secao N:" e leva o paragrafo
   daquela secao. E a versao seria da ideia de cortar por
   paragrafo: o corte respeita a unidade de sentido do texto.

Para cada estrategia o script mostra quantos chunks sairam, o
tamanho de cada um e quantos terminam no meio de uma frase. O
veredito final diz qual estrategia manteve inteira a frase do
prazo de reembolso, a frase que o capitulo 2 usou como pergunta.

Python 3.12. Versoes fixadas em requirements.txt.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

FONTE = "manual_atendimento.txt"
FRASE_ALVO = (
    "O prazo de reembolso e de 15 dias corridos apos a aprovacao do pedido."
)

DOCUMENTO = (
    "Manual de atendimento: reembolsos e planos\n"
    "\n"
    "Secao 1: Reembolso\n"
    "\n"
    "O prazo de reembolso e de 15 dias corridos apos a aprovacao "
    "do pedido. O valor volta para o mesmo cartao usado na compra. "
    "Se o cartao foi cancelado, o valor vai para a conta indicada "
    "pelo cliente no formulario de reembolso.\n"
    "\n"
    "Secao 2: Senhas\n"
    "\n"
    "A senha deve ter no minimo 12 caracteres, com pelo menos uma "
    "letra e um numero. Senhas expiradas nao podem ser reutilizadas. "
    "O cliente pode pedir uma nova senha pelo aplicativo, sem falar "
    "com o suporte.\n"
    "\n"
    "Secao 3: Planos\n"
    "\n"
    "O plano Premium inclui suporte 24h por chat e telefone, sem "
    "custo adicional. O suporte responde em ate 1 hora em dias "
    "uteis. A troca de plano vale a partir do proximo ciclo de "
    "cobranca, e o valor proporcional aparece na fatura seguinte."
)

TAMANHO = 300
OVERLAP = 60


def com_metadados(textos, estrategia):
    """Empacota os textos como Document, com fonte e estrategia."""
    docs = []
    for numero, texto in enumerate(textos, start=1):
        docs.append(
            Document(
                page_content=texto,
                metadata={
                    "fonte": FONTE,
                    "estrategia": estrategia,
                    "numero": numero,
                    "caracteres": len(texto),
                },
            )
        )
    return docs


def estrategia_fixa(texto):
    """Cortes de 300 caracteres, sem olhar para frase ou paragrafo."""
    textos = [texto[i : i + TAMANHO] for i in range(0, len(texto), TAMANHO)]
    return com_metadados(textos, "fixa")


def estrategia_recursiva(texto):
    """Recursiva: paragrafo, linha, frase, palavra, caractere."""
    divisor = RecursiveCharacterTextSplitter(
        chunk_size=TAMANHO,
        chunk_overlap=OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return com_metadados(divisor.split_text(texto), "recursiva")


def estrategia_secao(texto):
    """Uma secao por chunk: cabecalho e paragrafo juntos.

    O texto e dividido nos paragrafos e cada cabecalho "Secao N:"
    abre um chunk novo. O titulo do documento vai junto com a
    primeira secao. Nada aqui corta paragrafo no meio.
    """
    partes = [parte.strip() for parte in texto.split("\n\n") if parte.strip()]
    textos = []
    atual = ""
    prefixo = ""
    for parte in partes:
        if parte.startswith("Secao"):
            if atual:
                textos.append(atual)
            if prefixo:
                atual = prefixo + "\n\n" + parte
                prefixo = ""
            else:
                atual = parte
        elif atual:
            atual = atual + "\n\n" + parte
        else:
            prefixo = parte
    if atual:
        textos.append(atual)
    return com_metadados(textos, "secao")


def cortes_no_meio(docs):
    """Conta chunks que terminam no meio de uma frase."""
    fim_de_frase = (".", "!", "?", "\n")
    cortes = 0
    for doc in docs:
        texto = doc.page_content.rstrip()
        if texto and not texto.endswith(fim_de_frase):
            cortes += 1
    return cortes


def mostra(nome, docs):
    """Imprime o resumo e os chunks de uma estrategia."""
    tamanhos = [doc.metadata["caracteres"] for doc in docs]
    print(f"Estrategia: {nome}")
    print(f"  chunks: {len(docs)}")
    print(f"  caracteres por chunk: {tamanhos}")
    print(f"  cortes no meio da frase: {cortes_no_meio(docs)}")
    for doc in docs:
        numero = doc.metadata["numero"]
        print(f"  chunk {numero}: {doc.page_content!r}")
    print()


def main():
    print(f"Documento: {FONTE}, {len(DOCUMENTO)} caracteres.")
    print(f"Frase alvo: {FRASE_ALVO}")
    print()
    resultados = {
        "fixa (300 caracteres, sem overlap)": estrategia_fixa(DOCUMENTO),
        "recursiva (300 caracteres, overlap 60)": estrategia_recursiva(
            DOCUMENTO
        ),
        "secao (uma secao por chunk)": estrategia_secao(DOCUMENTO),
    }
    for nome, docs in resultados.items():
        mostra(nome, docs)
    print("Veredito: qual estrategia manteve a frase alvo inteira?")
    for nome, docs in resultados.items():
        inteira = any(FRASE_ALVO in doc.page_content for doc in docs)
        print(f"  {nome}: frase inteira = {inteira}")
    print("Estado: estrategias=3, documento=manual_atendimento.txt")


if __name__ == "__main__":
    main()
