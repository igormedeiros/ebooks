# exercicios/capitulo_04/main.py
# Exemplo mínimo de LCEL: prompt -> modelo -> parser, no mesmo padrão dos
# exercícios deste capítulo. Precisa de GOOGLE_API_KEY no .env.
# O LLM só é criado dentro de main(), depois da checagem da chave, para o
# script avisar que falta a chave em vez de quebrar na importação.
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Falta a GOOGLE_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        return
    prompt = ChatPromptTemplate.from_template(
        "Crie uma sinopse de filme de uma frase para o gênero: {genero}"
    )
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    parser = StrOutputParser()
    chain = prompt | model | parser
    print(chain.invoke({"genero": "Comédia de Ficção Científica"}))


if __name__ == "__main__":
    main()
