# capitulo_08/exercicio_1/main.py
import pytest
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser


def test_str_output_parser_com_string():
    parser = StrOutputParser()
    output = parser.invoke("Olá, mundo!")
    assert output == "Olá, mundo!"


def test_str_output_parser_com_mensagem():
    parser = StrOutputParser()
    output = parser.invoke(AIMessage(content="Olá, mundo!"))
    assert output == "Olá, mundo!"
