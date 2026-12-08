# Rate limiting com retentativa

A função `call_llm_with_retry` tenta a chamada até 5 vezes, com backoff
exponencial (1s, 2s, 4s, 8s). Ela recebe qualquer chamável, então a lógica
pode ser testada sem gastar chamada de API.

## Como rodar

```bash
uv run main.py            # sem chave: demonstração com LLM simulado
cp .env.sample .env       # com GOOGLE_API_KEY, chama o Gemini de verdade
uv run main.py
```
