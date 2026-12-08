# capitulo_08/exercicio_2/main.py
# Ativa os logs detalhados do LangChain e roda uma chain mínima, para ver
# no terminal cada passo que o LangChain executa. Precisa de GOOGLE_API_KEY no .env.
# O LLM só é criado dentro de main(), depois da checagem da chave, para o
# script avisar que falta a chave em vez de quebrar na importação.
import os
from dotenv import load_dotenv
from langchain.globals import set_debug, set_verbose
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
set_debug(True)      # Ativa logs detalhados
set_verbose(True)    # Mostra entradas e saídas legíveis


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Falta a GOOGLE_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        return
    prompt = ChatPromptTemplate.from_template("Resuma em uma frase: {texto}")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    chain = prompt | llm | StrOutputParser()
    print(chain.invoke({"texto": "LangChain facilita o desenvolvimento de apps com LLMs."}))


if __name__ == "__main__":
    main()
