# LangChain na Prática

Códigos do livro **LangChain na Prática: O primeiro passo com Agentes de IA**, de Igor Medeiros.

O livro constrói agentes de IA passo a passo, do primeiro Hello World com LangChain até um projeto final integrador, um assistente de viagem inteligente. Os capítulos 7 a 10 tratam de RAG avançado, agentes com memória e tools customizadas, LangGraph explícito e o projeto final integrador.

## Como rodar

Requer Python 3.12 e `uv`. Cada capítulo e cada exercício tem o seu próprio `pyproject.toml`, com as versões fixadas, e o seu `uv.lock`.

```bash
cd exercicios/capitulo_10/exercicio_1
uv sync
uv run main.py
```

Copie o `.env.sample` para `.env` e coloque as suas chaves. Os exercícios usam o Google Gemini (`GOOGLE_API_KEY`). O capítulo 5 e o capítulo 10 usam também a busca Tavily (`TAVILY_API_KEY`). O capítulo 9 usa também o LangSmith (`LANGSMITH_API_KEY`).

Os exercícios 2, 4 e 6 do capítulo 9 rodam sem chave de API. Os testes do capítulo 8 rodam sem chave, exceto o teste do exercício 6, que precisa de `GOOGLE_API_KEY`.

## Versões

Versões fixadas em 08/12/2026, Python 3.12: `langchain` 0.3.26, `langchain-core` 0.3.69, `langchain-google-genai` 2.1.8, `langchain-community` 0.3.27, `langchain-tavily` 0.2.10, `langchain-chroma` 0.2.4, `langchain-text-splitters` 0.3.8, `langchain-openai` 0.3.28, `langgraph` 1.0.1, `faiss-cpu` 1.16.1, `langsmith` 0.16.10, `pypdf` 5.8.0, `python-dotenv` 1.1.1.

## Arquivos

- `exercicios/capitulo_01` a `exercicios/capitulo_10`: exercícios dos capítulos 1 a 10, um diretório por capítulo
- `capitulos/`: o texto dos capítulos 1 a 10, prefácio, glossário e referências
- `ebook.md`: o manuscrito original do livro
- `.env.sample`: modelo do arquivo de chaves de API

## Livro

LangChain na Prática: O primeiro passo com Agentes de IA, Editora Agente. Livro em pt-BR, 10 capítulos.
