# capitulo_09/exercicio_4/main.py
# Bloqueio de PII antes de enviar a pergunta ao LLM.
# Nota: o manuscrito trazia este exemplo com o LayerupSecurity, que precisa
# de chave da Layerup e de chave da OpenAI. Aqui o bloqueio é feito em
# código, com expressões regulares para CPF, e-mail e telefone, então o
# exercício roda sem nenhuma chave de API. Para produção com guardrails
# gerenciados, o Layerup é a alternativa citada no capítulo.
import re

PADROES_PII = {
    "CPF": re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"),
    "e-mail": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "telefone": re.compile(r"\b\(?\d{2}\)?\s?\d{4,5}-?\d{4}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


def encontrar_pii(texto):
    """Devolve a lista de tipos de PII encontrados no texto."""
    return [nome for nome, padrao in PADROES_PII.items() if padrao.search(texto)]


def bloquear_pii(texto):
    """Levanta ValueError se o texto contiver PII; senão, devolve o texto."""
    encontrados = encontrar_pii(texto)
    if encontrados:
        raise ValueError(
            f"Entrada bloqueada: possível PII detectado ({', '.join(encontrados)}). "
            "Remova os dados pessoais e tente de novo."
        )
    return texto


def main():
    exemplos = [
        "Meu nome é Bob Dylan. Meu CPF é 123.456.789-09.",
        "Qual é a capital da França?",
        "Meu e-mail é bob@exemplo.com, pode me responder lá?",
    ]
    for texto in exemplos:
        try:
            bloquear_pii(texto)
            print(f"OK: {texto}")
        except ValueError as e:
            print(f"BLOQUEADO: {e}")


if __name__ == "__main__":
    main()
