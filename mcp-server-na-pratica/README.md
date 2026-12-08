# MCP Server na Prática

Códigos do livro **MCP Server na Prática: Construindo Backends de IA Seguros e Eficientes com Python**, de Igor Medeiros.

O projeto é o `mcp-loja`, um servidor MCP de uma loja de carros (clientes, carros e vendas), usado ao longo do livro: arquitetura, setup com `uv`, FastMCP, segurança e integração com o GitHub Copilot.

## Como rodar

Requer Python 3.12 e `uv`.

```bash
uv sync
uv run --with mcp mcp run src/server.py
```

O banco SQLite (`car_dealership.db`) é criado pelo próprio projeto com `setup_db.py`; o arquivo não acompanha o repositório.

## Arquivos

- `src/server.py`: o servidor MCP (FastMCP) e as ferramentas
- `src/sales_api.py`: operações de clientes, carros e vendas
- `src/setup_db.py`: criação do banco e das tabelas
- `src/config.py`: caminho do banco de dados
- `src/app_cli.py`: CLI de exemplo
- `pyproject.toml`: dependências do projeto

## Origem

O projeto original vive no repositório [igormedeiros/mcp-na-pratica](https://github.com/igormedeiros/mcp-na-pratica). Esta pasta é a cópia publicada junto com o livro.
