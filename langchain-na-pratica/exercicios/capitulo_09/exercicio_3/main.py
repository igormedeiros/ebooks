# capitulo_09/exercicio_3/main.py
# Tracing de um pipeline RAG com LangSmith.
# Nota: o manuscrito trazia este exemplo com o cliente da OpenAI; aqui ele
# usa o Gemini, como o resto dos capítulos 7 a 10 e as dependências do
# capítulo 9 (langchain, langchain-google-genai, langsmith).
# Precisa de GOOGLE_API_KEY e LANGSMITH_API_KEY no .env.
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"

DOCUMENTOS = [
    "Harrison Chase criou o LangChain em 2022.",
    "O LangChain é um framework para aplicações com LLMs.",
]


@traceable
def retriever(query):
    return [doc for doc in DOCUMENTOS if query.split()[0].lower() in doc.lower()] or DOCUMENTOS


@traceable
def rag(question):
    docs = retriever(question)
    prompt = ChatPromptTemplate.from_template(
        "Responda usando apenas: {docs}\n\nPergunta: {question}"
    )
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    chain = prompt | llm
    return chain.invoke({"docs": docs, "question": question}).content


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Falta a GOOGLE_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        return
    if not os.getenv("LANGSMITH_API_KEY"):
        print("Falta a LANGSMITH_API_KEY no .env. Sem ela, o trace não aparece no painel do LangSmith.")
        return
    print(rag("Onde Harrison trabalhou?"))


if __name__ == "__main__":
    main()
