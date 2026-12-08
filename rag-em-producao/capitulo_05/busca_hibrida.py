# capitulo_05/busca_hibrida.py
"""Busca hibrida e reranking no mesmo corpus, com antes e depois.

O corpus e um manual ficticio de atendimento, com 9 documentos
curtos: reembolso, senha, plano, erro ERR-1042, cancelamento,
troca de plano, horario do suporte, reembolso com cartao
cancelado e protocolo ALMEIDA-4471. Nenhum dado real e usado.

O script faz, para 2 perguntas:
1. busca vetorial (Chroma, embeddings locais, como no cap. 2);
2. busca por palavra (BM25 implementado aqui, sem pacote extra);
3. fusao das duas listas por reciprocal rank fusion (RRF);
4. rerank local, que le a pergunta e cada trecho juntos e
   ordena pela fracao de termos da pergunta presentes no trecho.

O rerank local e um substituto didatico do cross-encoder e da
API de Rerank da Cohere: ele existe para o capitulo rodar sem
chave de API. Em producao, o passo 4 seria uma chamada ao
reranker, com a mesma entrada (pergunta e candidatos) e a
mesma saida (lista ordenada com nota de relevancia).

Para cada pergunta o script imprime o top-5 de cada etapa, a
posicao do trecho certo antes e depois do rerank e a
precisao@1 e a precisao@5 da fusao e do rerank.

Python 3.12. Versoes fixadas em requirements.txt.
"""

import math
import re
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
    {
        "fonte": "doc_erro_1042.txt",
        "texto": "O erro ERR-1042 aparece quando a senha expirou "
        "e o cliente tenta entrar tres vezes seguidas. Para "
        "resolver, gere uma senha temporaria no painel do "
        "atendente e peca ao cliente para trocar no primeiro acesso.",
    },
    {
        "fonte": "doc_cancelamento.txt",
        "texto": "O cancelamento do plano pode ser feito pelo "
        "aplicativo, sem falar com o suporte. O valor "
        "proporcional aparece na fatura seguinte.",
    },
    {
        "fonte": "doc_troca_plano.txt",
        "texto": "A troca de plano vale a partir do proximo ciclo "
        "de cobranca, e o valor proporcional aparece na fatura "
        "seguinte.",
    },
    {
        "fonte": "doc_suporte_horario.txt",
        "texto": "O suporte por telefone funciona em dias uteis, "
        "das 8h as 18h. Fora desse horario, o atendimento e so "
        "por chat.",
    },
    {
        "fonte": "doc_reembolso_cartao.txt",
        "texto": "Se o cartao foi cancelado, o valor do reembolso "
        "vai para a conta indicada pelo cliente no formulario "
        "de reembolso.",
    },
    {
        "fonte": "doc_protocolo.txt",
        "texto": "ALMEIDA-4471: liberacao manual de acesso para "
        "clientes do plano Premium. O atendente abre o painel, "
        "confirma o documento do cliente e libera o acesso por "
        "24 horas.",
    },
]

PERGUNTAS = [
    {
        "pergunta": "Qual e o prazo de reembolso?",
        "certo": "doc_reembolso.txt",
    },
    {
        "pergunta": "O cliente Almeida viu o codigo ERR-1042, "
        "qual e o procedimento?",
        "certo": "doc_erro_1042.txt",
    },
]

K_RRF = 60
TOP_K = 5

# Palavras que nao ajudam a distinguir um trecho do outro. A
# lista e curta e declarada aqui, para o leitor ver o que saiu.
PARAR = {
    "o", "a", "os", "as", "de", "do", "da", "dos", "das", "em",
    "e", "que", "para", "com", "por", "se", "na", "no", "um",
    "uma", "ao", "qual", "como",
}


def tokens(texto):
    """Minusculas, so letras e numeros, sem palavra de parada.

    O hifen vira separador: ERR-1042 vira err e 1042, e
    ALMEIDA-4471 vira almeida e 4471. Sem isso, a pergunta
    "cliente Almeida" nao casaria com o codigo ALMEIDA-4471.
    """
    return [
        t
        for t in re.findall(r"[a-z0-9]+", texto.lower())
        if t not in PARAR
    ]


def notas_bm25(pergunta, docs_tokens, k1=1.5, b=0.75):
    """BM25: termo raro pesa mais, documento longo e descontado.

    Para cada termo da pergunta, soma o peso do termo no
    documento. O peso cresce com a frequencia do termo no
    documento, cai quando o documento e longo e cai quando o
    termo aparece em muitos documentos.
    """
    termos = tokens(pergunta)
    total = len(docs_tokens)
    media = sum(len(d) for d in docs_tokens) / total
    aparece_em = {}
    for doc in docs_tokens:
        for termo in set(doc):
            aparece_em[termo] = aparece_em.get(termo, 0) + 1
    notas = []
    for doc in docs_tokens:
        frequencia = {}
        for termo in doc:
            frequencia[termo] = frequencia.get(termo, 0) + 1
        nota = 0.0
        for termo in termos:
            if termo not in frequencia:
                continue
            idf = math.log(
                1 + (total - aparece_em[termo] + 0.5)
                / (aparece_em[termo] + 0.5)
            )
            tf = frequencia[termo]
            nota += (
                idf
                * (tf * (k1 + 1))
                / (tf + k1 * (1 - b + b * len(doc) / media))
            )
        notas.append(nota)
    return notas


def fusao_rrf(lista_vetorial, lista_bm25):
    """Junta duas listas ordenadas pela soma de 1 / (K + posicao).

    Cada lista vota nos seus 5 primeiros, e o voto vale mais
    no topo. Um documento que aparece nas duas listas soma
    os dois votos. O resultado e uma lista unica ordenada.
    """
    notas = {}
    for posicao, fonte in enumerate(lista_vetorial, start=1):
        notas[fonte] = notas.get(fonte, 0.0) + 1 / (K_RRF + posicao)
    for posicao, fonte in enumerate(lista_bm25, start=1):
        notas[fonte] = notas.get(fonte, 0.0) + 1 / (K_RRF + posicao)
    return sorted(notas.items(), key=lambda item: -item[1])


def reranqueia(pergunta, candidatos):
    """Rerank local: fracao de termos da pergunta no trecho.

    Le a pergunta e o trecho juntos, conta quantos termos
    distintos da pergunta aparecem no trecho e divide pelo
    total de termos da pergunta. O desempate usa a nota da
    fusao, para o trecho que ja estava bem colocado nao
    cair sem motivo.
    """
    termos = set(tokens(pergunta))
    textos = {doc["fonte"]: doc["texto"] for doc in DOCUMENTOS}
    notas = {}
    for fonte, nota_fusao in candidatos:
        presentes = set(tokens(textos[fonte])) & termos
        notas[fonte] = (len(presentes) / len(termos), nota_fusao)
    return sorted(
        notas.items(), key=lambda item: (-item[1][0], -item[1][1])
    )


def precisao_em_k(ordem, certo, k):
    """Fracao de trechos certos entre os k primeiros."""
    return sum(1 for fonte in ordem[:k] if fonte == certo) / k


def posicao_de(ordem, certo):
    """Posicao do trecho certo na lista, comecando em 1."""
    return ordem.index(certo) + 1


def mostra(titulo, itens, formato):
    """Imprime um top-5 com titulo e nota formatada."""
    print(f"  {titulo}")
    for posicao, (fonte, nota) in enumerate(itens, start=1):
        print(f"    {posicao}. {fonte} ({formato.format(nota)})")


def main():
    pasta = Path(__file__).resolve().parent
    indice = Chroma(
        collection_name="busca_hibrida",
        embedding_function=EmbeddingsLocais(),
        persist_directory=str(pasta / "indice_hibrido"),
    )
    existentes = indice.get()["ids"]
    if existentes:
        print(f"Indice: reutilizado, {len(existentes)} documentos.")
    else:
        docs = [
            Document(
                page_content=d["texto"],
                metadata={"fonte": d["fonte"]},
            )
            for d in DOCUMENTOS
        ]
        indice.add_documents(docs)
        print(f"Indice: criado agora, {len(docs)} documentos indexados.")

    textos = [d["texto"] for d in DOCUMENTOS]
    fontes = [d["fonte"] for d in DOCUMENTOS]
    docs_tokens = [tokens(texto) for texto in textos]
    print(f"Corpus: {len(DOCUMENTOS)} documentos ficticios.")
    print()

    for item in PERGUNTAS:
        pergunta = item["pergunta"]
        certo = item["certo"]
        print(f"Pergunta: {pergunta}")
        print(f"Trecho certo: {certo}")
        achados = indice.similarity_search_with_score(pergunta, k=TOP_K)
        ordem_vetorial = [doc.metadata["fonte"] for doc, _ in achados]
        mostra(
            "Vetorial (top-5, distancia, menor e melhor):",
            [(doc.metadata["fonte"], distancia) for doc, distancia in achados],
            "distancia {:.2f}",
        )
        notas = notas_bm25(pergunta, docs_tokens)
        ordem_bm25 = sorted(
            range(len(fontes)), key=lambda i: -notas[i]
        )[:TOP_K]
        mostra(
            "BM25 (top-5, nota, maior e melhor):",
            [(fontes[i], notas[i]) for i in ordem_bm25],
            "nota {:.2f}",
        )
        fusao = fusao_rrf(
            ordem_vetorial, [fontes[i] for i in ordem_bm25]
        )[:TOP_K]
        mostra(
            "Fusao RRF (top-5, nota, maior e melhor):",
            fusao,
            "nota {:.4f}",
        )
        ordem_fusao = [fonte for fonte, _ in fusao]
        apos = reranqueia(pergunta, fusao)
        mostra(
            "Rerank local (top-5, nota, maior e melhor):",
            [(fonte, nota[0]) for fonte, nota in apos],
            "nota {:.2f}",
        )
        ordem_rerank = [fonte for fonte, _ in apos]
        print(
            f"  Posicao do trecho certo: fusao "
            f"{posicao_de(ordem_fusao, certo)}, rerank "
            f"{posicao_de(ordem_rerank, certo)}"
        )
        print(
            f"  Precisao@1: fusao "
            f"{precisao_em_k(ordem_fusao, certo, 1):.2f}, rerank "
            f"{precisao_em_k(ordem_rerank, certo, 1):.2f}"
        )
        print(
            f"  Precisao@5: fusao "
            f"{precisao_em_k(ordem_fusao, certo, 5):.2f}, rerank "
            f"{precisao_em_k(ordem_rerank, certo, 5):.2f}"
        )
        print()

    print(
        f"Estado: documentos={len(DOCUMENTOS)}, "
        f"perguntas={len(PERGUNTAS)}, indice=./indice_hibrido"
    )


if __name__ == "__main__":
    main()
