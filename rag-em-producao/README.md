# RAG em Produção

Códigos do livro **RAG em Produção**, de Igor Medeiros: chunking, reranking, avaliação e observabilidade com Python, LangChain e LangGraph.

## Como rodar

Python 3.12. Crie um ambiente virtual, instale as dependências gerais e rode o script do capítulo:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python capitulo_02/hello_rag.py
```

Cada capítulo pode ter o seu próprio `requirements.txt`, com as dependências daquele exemplo.

## Capítulos com código

- `capitulo_01/diagnostico_rapido.py`: diagnóstico rápido de um RAG
- `capitulo_02/hello_rag.py`: primeiro RAG end-to-end
- `capitulo_03/chunking.py`: ingestão e chunking
- `capitulo_04/embeddings.py`: embeddings e busca vetorial
- `capitulo_05/busca_hibrida.py`: busca híbrida e reranking
- `capitulo_06/geracao_com_citacoes.py`: geração com citações
- `capitulo_08/avaliacao.py`: avaliação, precisão, recall e fidelidade
- `capitulo_09/observabilidade.py`: observabilidade, latência e custo
- `capitulo_10/projeto_final.py`: projeto final, RAG em pt-BR para documentos clínicos, com deploy

O capítulo 7 não tem código, ele trata do medo de ser substituído pela IA.

## Livro

RAG em Produção, Editora Agente, 2026. Livro em pt-BR, 10 capítulos, publicado na Amazon KDP.
