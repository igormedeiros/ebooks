# Chatbot em produção

Chain com tracing do LangSmith e validação de entrada: pergunta vazia ou
longa demais é rejeitada antes de chegar ao LLM.

## Como rodar

```bash
cp .env.sample .env   # e preencha GOOGLE_API_KEY e LANGSMITH_API_KEY
uv run main.py
```
