# Capítulo 9: Produção com LangChain

Exercícios de produção: tracing com LangSmith, rate limiting com retentativa,
tracing de pipeline RAG, bloqueio de PII, chatbot com validação e um grafo
LangGraph explícito.

## Exercícios

- `exercicio_1`: Hello World em produção com tracing
- `exercicio_2`: rate limiting com retentativa e backoff exponencial
- `exercicio_3`: tracing de um pipeline RAG
- `exercicio_4`: bloqueio de PII (roda sem chave de API)
- `exercicio_5`: chatbot em produção com validação de entrada
- `exercicio_6`: LangGraph explícito, grafo mínimo (roda sem chave de API)

## Como rodar

```bash
cp .env.sample .env   # e preencha GOOGLE_API_KEY e LANGSMITH_API_KEY
uv sync
uv run exercicio_1/main.py
```

Os exercícios 2, 4 e 6 rodam sem chave de API. Os exercícios 1, 3 e 5
precisam de `GOOGLE_API_KEY` e `LANGSMITH_API_KEY` no `.env`.

## Deploy

O `Dockerfile` e o `requirements.txt` deste diretório sobem o exercício 1
em um contêiner:

```bash
docker build -t langchain-prod .
docker run --env-file .env langchain-prod
```
