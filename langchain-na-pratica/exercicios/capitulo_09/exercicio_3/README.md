# Tracing de um pipeline RAG

O `retriever` e o `rag` são decorados com `@traceable`, então cada passo do
pipeline aparece como um nó no trace do LangSmith.

## Como rodar

```bash
cp .env.sample .env   # e preencha GOOGLE_API_KEY e LANGSMITH_API_KEY
uv run main.py
```
