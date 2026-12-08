# Hello World em produção com tracing

Demonstra logging, tracing e boas práticas de produção: a chain é decorada
com `@traceable` e o trace aparece no painel do LangSmith.

## Como rodar

```bash
cp .env.sample .env   # e preencha GOOGLE_API_KEY e LANGSMITH_API_KEY
uv run main.py
```
