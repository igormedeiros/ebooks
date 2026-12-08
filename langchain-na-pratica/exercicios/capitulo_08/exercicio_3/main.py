# capitulo_08/exercicio_3/main.py
# Habilita o tracing do LangSmith. A chave vem do .env; se não estiver lá,
# o script pede a chave no terminal, sem escrevê-la no código.
import os
from dotenv import load_dotenv

load_dotenv()


def main():
    api_key = os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        import getpass
        api_key = getpass.getpass("Digite sua LangSmith API key: ")
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    print("Tracing do LangSmith habilitado.")


if __name__ == "__main__":
    main()
