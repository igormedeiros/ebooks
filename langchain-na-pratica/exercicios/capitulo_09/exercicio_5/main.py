# capitulo_09/exercicio_5/main.py
# Chatbot em produção: chain com tracing e validação de entrada.
# Precisa de GOOGLE_API_KEY e LANGSMITH_API_KEY no .env.
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"


def validar_pergunta(pergunta):
    pergunta = pergunta.strip()
    if not pergunta:
        raise ValueError("A pergunta não pode estar vazia.")
    if len(pergunta) > 500:
        raise ValueError("A pergunta é longa demais (máximo de 500 caracteres).")
    return pergunta


@traceable
def atendimento_chain(pergunta):
    pergunta = validar_pergunta(pergunta)
    prompt = ChatPromptTemplate.from_template("Responda como atendente: {pergunta}")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    chain = prompt | llm
    return chain.invoke({"pergunta": pergunta}).content


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Falta a GOOGLE_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        return
    if not os.getenv("LANGSMITH_API_KEY"):
        print("Falta a LANGSMITH_API_KEY no .env. Sem ela, o trace não aparece no painel do LangSmith.")
        return
    print(atendimento_chain("Quais são os horários de funcionamento?"))


if __name__ == "__main__":
    main()
