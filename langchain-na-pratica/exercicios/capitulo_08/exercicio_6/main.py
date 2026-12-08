# capitulo_08/exercicio_6/main.py
# Teste do comportamento com filme desconhecido. A chain é a mesma do
# exercicio_5, definida dentro do teste para não depender de import entre
# pastas. Precisa de GOOGLE_API_KEY no .env; sem ela, o teste é pulado.
import os
import pytest
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


@pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"), reason="precisa de GOOGLE_API_KEY no .env"
)
def test_filme_desconhecido():
    prompt = ChatPromptTemplate.from_template("Quem dirigiu {filme}?")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    chain = prompt | llm
    resposta = chain.invoke({"filme": "FilmeInexistente"})
    assert "Desculpe" in resposta.content or resposta.content == ""
