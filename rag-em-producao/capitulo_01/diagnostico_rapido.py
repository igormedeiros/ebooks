# capitulo_01/diagnostico_rapido.py
"""Diagnóstico rápido de um RAG: 5 perguntas, 1 modo de falha por caso.

Uso: rode contra um RAG que já existe. Para cada caso, responda
com o que o sistema de fato fez, não com o que ele deveria ter
feito. O script classifica a falha em recuperação, geração, dados
ou prompt, ou marca o caso como ok.

Python 3.12. Dependências: nenhuma além da biblioteca padrão.
"""

MODOS = {
    "recuperacao": "o trecho recuperado não era o certo",
    "geracao": "o trecho estava certo, a resposta errou",
    "dados": "o documento de origem estava desatualizado",
    "prompt": "a pergunta era ambígua demais para recuperar bem",
    "ok": "trecho certo, resposta certa e com fonte",
}

# Cada caso é um registro do que aconteceu de verdade.
# trecho_certo: o trecho recuperado continha a resposta?
# cita_fonte: a resposta apontou o trecho que usou?
# inventa: a resposta trouxe algo que não estava no trecho?
CASOS = [
    {
        "id": 1,
        "pergunta": "Qual é o prazo de reembolso?",
        "trecho_recuperado": "O plano Premium inclui suporte 24h.",
        "trecho_certo": False,
        "cita_fonte": False,
        "inventa": False,
        "documento_desatualizado": False,
        "pergunta_ambigua": False,
    },
    {
        "id": 2,
        "pergunta": "Quantos caracteres a senha precisa ter?",
        "trecho_recuperado": "A senha deve ter no mínimo 12 caracteres.",
        "trecho_certo": True,
        "cita_fonte": False,
        "inventa": True,
        "documento_desatualizado": False,
        "pergunta_ambigua": False,
    },
    {
        "id": 3,
        "pergunta": "Qual é o prazo de reembolso?",
        "trecho_recuperado": "Prazo de reembolso: 30 dias (doc. de 2022).",
        "trecho_certo": True,
        "cita_fonte": True,
        "inventa": False,
        "documento_desatualizado": True,
        "pergunta_ambigua": False,
    },
    {
        "id": 4,
        "pergunta": "Quanto custa?",
        "trecho_recuperado": "Veja a tabela de preços no site.",
        "trecho_certo": False,
        "cita_fonte": False,
        "inventa": False,
        "documento_desatualizado": False,
        "pergunta_ambigua": True,
    },
    {
        "id": 5,
        "pergunta": "O plano Premium tem suporte 24h?",
        "trecho_recuperado": "O plano Premium inclui suporte 24h.",
        "trecho_certo": True,
        "cita_fonte": True,
        "inventa": False,
        "documento_desatualizado": False,
        "pergunta_ambigua": False,
    },
]


def diagnosticar(caso):
    """Classifica um caso. A ordem importa: dados e prompt vêm antes."""
    if caso["pergunta_ambigua"]:
        return "prompt"
    if caso["documento_desatualizado"]:
        return "dados"
    if not caso["trecho_certo"]:
        return "recuperacao"
    if caso["inventa"] or not caso["cita_fonte"]:
        return "geracao"
    return "ok"


def main():
    resumo = {modo: 0 for modo in MODOS}
    for caso in CASOS:
        modo = diagnosticar(caso)
        resumo[modo] += 1
        print(f"Caso {caso['id']}: {caso['pergunta']}")
        print(f"  trecho: {caso['trecho_recuperado']}")
        print(f"  modo: {modo}: {MODOS[modo]}")
    print("Resumo: " + ", ".join(
        f"{modo}={total}" for modo, total in resumo.items() if total
    ))


if __name__ == "__main__":
    main()
