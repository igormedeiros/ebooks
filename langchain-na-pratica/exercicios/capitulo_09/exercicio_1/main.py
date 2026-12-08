# capitulo_09/exercicio_1/main.py
# Hello World em produção com tracing (LangSmith).
# Precisa de GOOGLE_API_KEY e LANGSMITH_API_KEY no .env.
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"


@traceable
def hello_chain(topico):
    prompt = ChatPromptTemplate.from_template("Escreva uma frase sobre {topico}")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    chain = prompt | llm
    return chain.invoke({"topico": topico}).content


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Falta a GOOGLE_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        return
    if not os.getenv("LANGSMITH_API_KEY"):
        print("Falta a LANGSMITH_API_KEY no .env. Sem ela, o trace não aparece no painel do LangSmith.")
        return
    print(hello_chain("produção de IA"))


if __name__ == "__main__":
    main()
