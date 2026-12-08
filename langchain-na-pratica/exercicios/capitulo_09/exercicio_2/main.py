# capitulo_09/exercicio_2/main.py
# Rate limiting com retentativa e backoff exponencial.
# A função recebe qualquer chamável, então dá para testar a lógica sem
# gastar chamada de API: sem chave no .env, o main() roda uma demonstração
# com um LLM simulado que falha duas vezes antes de responder.
import os
import time
from dotenv import load_dotenv

load_dotenv()


def call_llm_with_retry(call, max_retries=5, initial_delay=1):
    for i in range(max_retries):
        try:
            return call()
        except Exception as e:
            if i == max_retries - 1:
                raise
            delay = initial_delay * (2 ** i)
            print(f"Erro: {e}. Retentando em {delay}s...")
            time.sleep(delay)
    raise Exception("Falha após múltiplas tentativas.")


def main():
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        resposta = call_llm_with_retry(lambda: llm.invoke("Diga olá em uma frase."))
        print(resposta.content)
        return

    print("Sem GOOGLE_API_KEY no .env: demonstração com LLM simulado.")
    tentativas = {"n": 0}

    def llm_simulado():
        tentativas["n"] += 1
        if tentativas["n"] < 3:
            raise RuntimeError("429 Resource exhausted (simulado)")
        return "Olá, mundo!"

    print(call_llm_with_retry(llm_simulado, initial_delay=0))


if __name__ == "__main__":
    main()
