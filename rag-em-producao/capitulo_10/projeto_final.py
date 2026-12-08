# capitulo_10/projeto_final.py
"""Projeto final: RAG em pt-BR sobre documentos clinicos ficticios.

AVISO: todo o corpus deste script e FICTICIO. Os documentos foram
inventados para este livro, nao descrevem pacientes reais, nao
trazem diagnosticos reais e nao servem como orientacao de saude.
Nenhum dado real de saude e usado neste livro (lacuna L8 do
research bundle). O que voce aprende aqui, voce leva para dados
reais com o cuidado que eles exigem.

O pipeline junta as pecas dos capitulos 2 a 9: ingestao e chunking
(cap. 3), embeddings locais (cap. 4), busca hibrida e reranking
(cap. 5), geracao com citacao e recusa (cap. 6), avaliacao (cap. 8)
e observabilidade (cap. 9), tudo orquestrado por um grafo LangGraph
(B02). O indice e Chroma (B08), o mesmo do hello world do cap. 2.
Em producao, o banco troca por pgvector (B07) sem mudar o grafo:
a troca e no vector store, nao no pipeline.

Modos de uso:
    python projeto_final.py            roda o pipeline e a avaliacao
    python projeto_final.py --servir   sobe a API local na porta 8000

Python 3.12. Versoes fixadas em requirements.txt.
"""

import argparse
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from chromadb.utils import embedding_functions
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Corpus ficticio. Cada documento carrega o carimbo FICTICIO no texto.
# ---------------------------------------------------------------------------

DOCUMENTOS = [
    {
        "fonte": "doc_triagem.txt",
        "texto": (
            "Documento FICTICIO. Clinica Vale Verde, unidade ficticia. "
            "Fluxo de triagem: ao chegar, o paciente passa pelo cadastro "
            "na recepcao, pela afericao de sinais vitais e, depois, "
            "pela classificacao por cores. A cor vermelha indica "
            "atendimento imediato, a amarela indica atendimento em ate "
            "30 minutos e a verde indica atendimento por ordem de "
            "chegada. O acompanhante aguarda na sala de espera."
        ),
    },
    {
        "fonte": "doc_preparo_exame.txt",
        "texto": (
            "Documento FICTICIO. Preparo para o exame de sangue da "
            "Clinica Vale Verde, unidade ficticia: o jejum e de 8 horas "
            "antes da coleta, agua esta liberada durante o jejum e o "
            "paciente deve trazer documento com foto e o pedido do "
            "exame. A coleta acontece das 7h as 10h, por ordem de "
            "chegada, e o resultado sai em ate 2 dias uteis."
        ),
    },
    {
        "fonte": "doc_agendamento.txt",
        "texto": (
            "Documento FICTICIO. Agendamento de consultas na Clinica "
            "Vale Verde, unidade ficticia: o agendamento e feito pelo "
            "telefone, pelo aplicativo ou na recepcao. Para remarcar, "
            "o paciente avisa com ate 24 horas de antecedencia e "
            "escolhe um novo horario disponivel. No dia da consulta, "
            "chegar com 15 minutos de antecedencia e trazer documento "
            "com foto e a carteirinha do convenio."
        ),
    },
    {
        "fonte": "doc_alta.txt",
        "texto": (
            "Documento FICTICIO. Orientacoes de alta da Clinica Vale "
            "Verde, unidade ficticia: o paciente recebe o resumo da "
            "alta impresso, com a data do retorno marcada para 7 dias "
            "depois. Em caso de piora dos sintomas, o paciente deve "
            "procurar a unidade novamente ou ligar para o telefone da "
            "clinica. O retorno e agendado na recepcao, antes de sair."
        ),
    },
    {
        "fonte": "doc_medicacao.txt",
        "texto": (
            "Documento FICTICIO. Guarda de medicamentos em casa, guia "
            "da Clinica Vale Verde, unidade ficticia: guardar em lugar "
            "seco e fresco, longe do calor do banheiro e da cozinha, "
            "fora do alcance de criancas, e conferir a validade na "
            "embalagem antes de usar. Medicamento vencido deve ser "
            "devolvido na farmacia da unidade, nunca jogado no lixo "
            "comum."
        ),
    },
]

# Perguntas da avaliacao: 4 com resposta no corpus e 1 fora dele.
# A ultima pergunta e o caso "nao sei": a resposta certa e recusar.
AVALIACAO = [
    ("Qual e o jejum necessario antes do exame de sangue?",
     "doc_preparo_exame.txt"),
    ("Como faco para remarcar uma consulta?",
     "doc_agendamento.txt"),
    ("O que acontece na triagem quando chego a clinica?",
     "doc_triagem.txt"),
    ("Como devo guardar os medicamentos em casa?",
     "doc_medicacao.txt"),
    ("Qual e a dose do remedio para dor de cabeca?", None),
]

# Limite de distancia para aceitar um trecho. Acima disso, o sistema
# recusa, em vez de citar um trecho qualquer (cap. 6).
LIMITE_DISTANCIA = 1.0
TOP_K_BUSCA = 5
TOP_K_FINAL = 2


class EmbeddingsLocais(Embeddings):
    """Adapta a funcao de embedding padrao do Chroma para o LangChain."""

    def __init__(self):
        self.funcao = embedding_functions.DefaultEmbeddingFunction()

    def embed_documents(self, textos):
        return self.funcao(textos)

    def embed_query(self, texto):
        return self.funcao([texto])[0]


class Estado(TypedDict):
    """Estado do grafo: cada no le e escreve uma parte dele (cap. 2)."""

    pergunta: str
    trechos: list
    reranqueados: list
    resposta: str
    fontes: list
    recusou: bool


# Palavras de funcao que nao dizem nada sobre o assunto. Sem elas,
# a pontuacao lexica nao casa pergunta fora do corpus com trecho
# qualquer so porque as duas usam "para" ou "qual".
STOPWORDS = {
    "para", "qual", "quais", "como", "onde", "quando", "devo", "deve",
    "devem", "faco", "fazer", "posso", "posso", "sao", "dos", "das",
    "com", "por", "que", "uma", "uns", "umas", "seu", "sua", "meu",
    "minha", "esse", "essa", "este", "esta", "isso", "isto", "e", "o",
    "a", "os", "as", "de", "do", "da", "em", "no", "na", "ao", "se",
    "voce", "nos", "ele", "ela", "eles", "elas", "foi", "era", "ser",
    "ter", "tem", "ha", "mais", "menos", "muito", "pouco", "ja", "so",
}


def palavras_chave(texto):
    """Palavras com 3 letras ou mais, sem repeticao e sem stopwords."""
    palavras = re.findall(r"[a-z]{3,}", texto.lower())
    return {palavra for palavra in palavras if palavra not in STOPWORDS}


def pontuacao_lexica(pergunta, trecho):
    """Fracao das palavras da pergunta que aparecem no trecho."""
    chaves = palavras_chave(pergunta)
    if not chaves:
        return 0.0
    presentes = sum(1 for palavra in chaves if palavra in trecho.lower())
    return presentes / len(chaves)


def no_recuperar(estado):
    """Busca densa no Chroma: os 5 trechos mais proximos da pergunta."""
    achados = INDICE.similarity_search_with_score(
        estado["pergunta"], k=TOP_K_BUSCA
    )
    estado["trechos"] = [
        {"doc": doc, "distancia": distancia}
        for doc, distancia in achados
    ]
    return estado


def no_reranquear(estado):
    """Busca hibrida: distancia densa mais pontuacao lexica (cap. 5).

    A nota final soma a proximidade densa com metade da pontuacao
    lexica. Trecho que casa no sentido e nas palavras sobe.
    """
    ranqueados = []
    for item in estado["trechos"]:
        doc = item["doc"]
        lexica = pontuacao_lexica(estado["pergunta"], doc.page_content)
        nota = (1.0 - item["distancia"]) + 0.5 * lexica
        ranqueados.append(
            {"doc": doc, "distancia": item["distancia"],
             "lexica": lexica, "nota": nota}
        )
    ranqueados.sort(key=lambda item: item["nota"], reverse=True)
    estado["reranqueados"] = ranqueados[:TOP_K_FINAL]
    return estado


# Frases de carimbo do corpus ficticio: identificam o documento,
# mas nao respondem pergunta nenhuma. Fora da geracao.
CARIMBOS = {"documento ficticio", "clinica vale verde, unidade ficticia"}


def frases_com_termos(pergunta, texto):
    """Frases do trecho que contem alguma palavra da pergunta.

    Os carimbos do corpus ficticio ficam fora, e a primeira frase
    util vira o fallback quando nenhuma frase casa com a pergunta.
    """
    chaves = palavras_chave(pergunta)
    frases = [frase.strip() for frase in texto.split(".") if frase.strip()]
    frases = [
        frase for frase in frases
        if frase.lower() not in CARIMBOS
    ]
    uteis = [
        frase for frase in frases
        if any(palavra in frase.lower() for palavra in chaves)
    ]
    return uteis if uteis else frases[:1]


def no_gerar(estado):
    """Geracao por gabarito, com citacao, ou recusa (cap. 6).

    Recusa quando o melhor trecho esta longe demais ou quando
    nenhuma palavra da pergunta aparece no trecho. A recusa e a
    resposta certa para pergunta fora do corpus.
    """
    melhor = estado["reranqueados"][0]
    pergunta = estado["pergunta"]
    if melhor["distancia"] > LIMITE_DISTANCIA or melhor["lexica"] == 0.0:
        estado["resposta"] = (
            "Nao sei responder com os documentos indexados."
        )
        estado["fontes"] = []
        estado["recusou"] = True
        return estado
    partes = []
    fontes = []
    for item in estado["reranqueados"]:
        doc = item["doc"]
        fonte = doc.metadata["fonte"]
        # O segundo trecho so entra se mais da metade das palavras da
        # pergunta aparecerem nele. Sem esse corte, o k=2 cola um
        # trecho vizinho sem assunto na resposta, e a citacao extra
        # vira ruido, nao evidencia.
        if partes and item["lexica"] <= 0.5:
            continue
        frases = frases_com_termos(pergunta, doc.page_content)
        for frase in frases[:1]:
            partes.append(f"{frase}. [fonte: {fonte}]")
        if fonte not in fontes:
            fontes.append(fonte)
    estado["resposta"] = " ".join(partes)
    estado["fontes"] = fontes
    estado["recusou"] = False
    return estado


def montar_grafo():
    """O pipeline final como grafo LangGraph: recuperar, reranquear,
    gerar. Cada no deixa rastro no estado, como no cap. 2."""
    grafo = StateGraph(Estado)
    grafo.add_node("recuperar", no_recuperar)
    grafo.add_node("reranquear", no_reranquear)
    grafo.add_node("gerar", no_gerar)
    grafo.set_entry_point("recuperar")
    grafo.add_edge("recuperar", "reranquear")
    grafo.add_edge("reranquear", "gerar")
    grafo.add_edge("gerar", END)
    return grafo.compile()


def construir_indice(pasta):
    """Ingestao (cap. 3) e indice (cap. 2), reutilizados na 2a vez."""
    indice = Chroma(
        collection_name="projeto_final",
        embedding_function=EmbeddingsLocais(),
        persist_directory=str(pasta / "indice_final"),
    )
    if indice.get()["ids"]:
        print(f"Indice: reutilizado, {len(indice.get()['ids'])} chunks.")
        return indice
    divisor = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = []
    for item in DOCUMENTOS:
        for numero, parte in enumerate(divisor.split_text(item["texto"]), 1):
            docs.append(
                Document(
                    page_content=parte,
                    metadata={
                        "fonte": item["fonte"],
                        "chunk": numero,
                        "caracteres": len(parte),
                        "ficticio": True,
                    },
                )
            )
    indice.add_documents(docs)
    print(f"Indice: criado agora, {len(docs)} chunks indexados.")
    return indice


def registrar_observabilidade(pasta, registro):
    """Uma linha por pergunta, em JSONL (cap. 9)."""
    caminho = pasta / "observabilidade.jsonl"
    with open(caminho, "a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")


def responder(grafo, pasta, pergunta, registrar=True):
    """Roda o grafo para uma pergunta e registra a observabilidade."""
    inicio = time.time()
    resultado = grafo.invoke({"pergunta": pergunta})
    latencia = round(time.time() - inicio, 2)
    if registrar:
        registrar_observabilidade(
            pasta,
            {
                "pergunta": pergunta,
                "fontes": resultado["fontes"],
                "recusou": resultado["recusou"],
                "latencia_s": latencia,
            },
        )
    return resultado, latencia


def avaliacao(grafo, pasta):
    """Roda as 5 perguntas e imprime as metricas (cap. 8)."""
    print("Avaliacao: 5 perguntas, 4 com resposta e 1 recusa esperada.")
    acertos = 0
    recusas_certas = 0
    for numero, (pergunta, fonte_esperada) in enumerate(AVALIACAO, 1):
        resultado, latencia = responder(grafo, pasta, pergunta)
        fonte_certa = fonte_esperada in resultado["fontes"]
        if fonte_esperada is None:
            recusa_certa = resultado["recusou"]
            recusas_certas += int(recusa_certa)
            marca = "recusa certa" if recusa_certa else "recusa errada"
        else:
            acertos += int(fonte_certa)
            marca = "fonte certa" if fonte_certa else "fonte errada"
        print(f"  {numero}. {pergunta}")
        print(f"     Resposta: {resultado['resposta']}")
        print(f"     Fontes: {resultado['fontes']}, {marca}, {latencia}s")
    print(f"Metricas: fontes certas={acertos}/4, "
          f"recusas certas={recusas_certas}/1")
    print("Estado: corpus=ficticio, documentos=5, perguntas=5")


def main():
    parser = argparse.ArgumentParser(
        description="Projeto final: RAG em pt-BR, corpus ficticio."
    )
    parser.add_argument(
        "--servir", action="store_true",
        help="sobe a API local na porta 8000",
    )
    args = parser.parse_args()
    pasta = Path(__file__).resolve().parent
    global INDICE
    INDICE = construir_indice(pasta)
    grafo = montar_grafo()
    if args.servir:
        servir(grafo, pasta)
        return
    avaliacao(grafo, pasta)
    print("Limites: corpus ficticio, 5 documentos, sem dado real de "
          "saude, sem validacao clinica, respostas so citam o corpus.")


class Manipulador(BaseHTTPRequestHandler):
    """API minima: POST /perguntar com {"pergunta": "..."}."""

    grafo = None
    pasta = None

    def do_POST(self):
        if self.path != "/perguntar":
            self.send_response(404)
            self.end_headers()
            return
        tamanho = int(self.headers.get("Content-Length", 0))
        corpo = json.loads(self.rfile.read(tamanho) or b"{}")
        resultado, _ = responder(
            self.grafo, self.pasta, corpo.get("pergunta", ""), registrar=True
        )
        payload = json.dumps(
            {"resposta": resultado["resposta"],
             "fontes": resultado["fontes"],
             "recusou": resultado["recusou"]},
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def servir(grafo, pasta):
    """Sobe a API local. Deploy real: trocar por FastAPI e pgvector,
    com o mesmo grafo, e subir em container (ver cap. 10)."""
    Manipulador.grafo = grafo
    Manipulador.pasta = pasta
    servidor = HTTPServer(("127.0.0.1", 8000), Manipulador)
    print("API local em http://127.0.0.1:8000/perguntar")
    print("Teste: curl -X POST http://127.0.0.1:8000/perguntar "
          "-d '{\"pergunta\": \"Qual e o jejum necessario?\"}'")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nAPI encerrada.")
        sys.exit(0)


if __name__ == "__main__":
    main()
