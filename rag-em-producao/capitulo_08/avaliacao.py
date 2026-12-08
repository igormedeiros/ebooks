# capitulo_08/avaliacao.py
"""Avaliacao de um RAG pequeno, com metricas implementadas na mao.

O capitulo 8 ensina as 4 metricas do RAGAS (Es et al., 2023) de
forma conceitual e roda aqui uma implementacao propria, pequena e
deterministica, sobre um conjunto de teste sintetico em pt-BR.
Nada aqui chama a API do RAGAS: ela mudou desde 2023 (nomes de
colunas e de classes, repositorio migrado), e o objetivo do
capitulo e ensinar o que cada metrica condena, nao decorar uma
chamada que pode mudar de novo. A documentacao oficial vigente
esta em https://docs.ragas.io

O que o script mede, por pergunta:
  precisao de contexto: dos trechos trazidos, quantos sao uteis.
  recall de contexto: dos trechos uteis, quantos voltaram.
  fidelidade: quanto da resposta esta apoiado no contexto trazido.
  correcao da resposta: quanto do gabarito aparece na resposta.

Duas configuracoes, uma unica mudanca entre elas, o tamanho do
chunk (cap. 3): A usa o documento inteiro como chunk, B quebra
cada documento em frases. O resto e igual, k = 2 nos dois casos.
Se os numeros mudarem, foi o chunking, nao outra coisa.

Recuperacao propositalmente simples: sobreposicao de palavras
da pergunta com o chunk, com um casamento por prefixo (trocar
casa com troca) que faz o papel de um stemming de bolso. Geracao
tambem simples, igual a do cap. 2: a primeira frase do melhor
trecho. Avaliar um sistema simples com metrica honesta ensina
mais do que avaliar um sistema complicado sem metrica nenhuma.

Documentos e perguntas sao ficticios, declarados como sinteticos
no capitulo. Nenhum dado real e usado neste livro.

Somente biblioteca padrao. Python 3.12.3. Nada para instalar.
"""

import re

PALAVRAS_IGNORADAS = {
    "o", "a", "os", "as", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "para", "com", "sem",
    "e", "é", "que", "qual", "como", "quando", "onde", "se",
    "um", "uma", "uns", "umas", "ao", "aos", "à", "às",
    "pelo", "pela", "pelos", "pelas", "seu", "sua", "seus", "suas",
    "meu", "minha", "pode", "ser", "deve", "até", "após",
    "esse", "essa", "este", "esta", "isso", "não", "mais", "cada",
    "entre", "sobre", "também", "já", "só", "mas", "ou",
}

DOCUMENTOS = [
    (
        "doc_reembolso",
        "O prazo de reembolso é de 15 dias corridos após a "
        "aprovação do pedido. O valor volta para o mesmo cartão "
        "usado na compra.",
    ),
    (
        "doc_senha",
        "A senha deve ter no mínimo 12 caracteres, com pelo "
        "menos uma letra e um número. Senhas expiradas não "
        "podem ser reutilizadas.",
    ),
    (
        "doc_plano",
        "O plano Premium inclui suporte 24h por chat e "
        "telefone, sem custo adicional. O suporte responde em "
        "até 1 hora em dias úteis.",
    ),
    (
        "doc_frete",
        "O frete é grátis para compras acima de R$ 199. Abaixo "
        "desse valor, o frete custa R$ 19,90 e o prazo de "
        "entrega é de 5 dias úteis.",
    ),
    (
        "doc_troca",
        "A troca pode ser feita em até 30 dias após o "
        "recebimento. O produto precisa estar sem uso e na "
        "embalagem original.",
    ),
    (
        "doc_pagamento",
        "O pagamento pode ser feito no cartão de crédito em até "
        "12 vezes sem juros, no boleto à vista ou no Pix com 5% "
        "de desconto.",
    ),
]

PERGUNTAS = [
    {
        "pergunta": "Qual é o prazo de reembolso?",
        "gabarito": "15 dias corridos após a aprovação do pedido.",
        "relevantes_a": {"doc_reembolso"},
        "relevantes_b": {"doc_reembolso#1"},
    },
    {
        "pergunta": "Como deve ser a senha?",
        "gabarito": "no mínimo 12 caracteres, com pelo menos "
        "uma letra e um número.",
        "relevantes_a": {"doc_senha"},
        "relevantes_b": {"doc_senha#1"},
    },
    {
        "pergunta": "O que o plano Premium inclui e em quanto "
        "tempo o suporte responde?",
        "gabarito": "suporte 24h por chat e telefone, sem custo "
        "adicional, e responde em até 1 hora em dias úteis.",
        "relevantes_a": {"doc_plano"},
        "relevantes_b": {"doc_plano#1", "doc_plano#2"},
    },
    {
        "pergunta": "Quando o frete é grátis e qual é o prazo "
        "de entrega?",
        "gabarito": "para compras acima de R$ 199, e o prazo de "
        "entrega é de 5 dias úteis.",
        "relevantes_a": {"doc_frete"},
        "relevantes_b": {"doc_frete#1", "doc_frete#2"},
    },
    {
        "pergunta": "Em quanto tempo posso trocar o produto?",
        "gabarito": "em até 30 dias após o recebimento.",
        "relevantes_a": {"doc_troca"},
        "relevantes_b": {"doc_troca#1"},
    },
]

PERGUNTA_SEM_RESPOSTA = "Qual é o endereço da loja física?"

RESPOSTA_INVENTADA = (
    "O prazo de reembolso é de 2 dias e o frete é grátis "
    "para sempre."
)

K = 2


def palavras_conteudo(texto):
    """Palavras de um texto, sem pontuacao e sem palavras vazias."""
    achadas = re.findall(r"[\w]+", texto.lower(), flags=re.UNICODE)
    return [p for p in achadas if p not in PALAVRAS_IGNORADAS]


def casa(palavra_pergunta, palavra_chunk):
    """Casa por igualdade ou por prefixo, o stemming de bolso.

    trocar casa com troca, reembolso com reembolsar. So vale
    para palavras com 4 letras ou mais, para nao casar 'dia'
    com 'dias' por acidente de prefixo curto demais. Na
    verdade 'dia' e 'dias' casam, e esta certo: sao a mesma
    palavra no singular e no plural.
    """
    if len(palavra_pergunta) < 4 or len(palavra_chunk) < 4:
        return palavra_pergunta == palavra_chunk
    return (
        palavra_pergunta == palavra_chunk
        or palavra_chunk.startswith(palavra_pergunta)
        or palavra_pergunta.startswith(palavra_chunk)
    )


def pontuar(pergunta, chunk):
    """Quantos termos da pergunta aparecem no chunk."""
    termos = palavras_conteudo(pergunta)
    palavras = palavras_conteudo(chunk)
    pontos = 0
    for termo in termos:
        if any(casa(termo, palavra) for palavra in palavras):
            pontos += 1
    return pontos


def montar_chunks(modo):
    """Monta os chunks. A: documento inteiro. B: uma frase por chunk."""
    chunks = []
    for fonte, texto in DOCUMENTOS:
        if modo == "A":
            chunks.append((fonte, texto))
        else:
            frases = [f.strip() for f in texto.split(".") if f.strip()]
            for i, frase in enumerate(frases, start=1):
                chunks.append((f"{fonte}#{i}", frase + "."))
    return chunks


def recuperar(pergunta, chunks):
    """Devolve os k melhores chunks com pontuacao maior que zero."""
    com_pontos = [(pontuar(pergunta, texto), fonte, texto)
                  for fonte, texto in chunks]
    com_pontos.sort(key=lambda item: -item[0])
    return [(fonte, texto) for pontos, fonte, texto in com_pontos
            if pontos > 0][:K]


def gerar(recuperados):
    """Gabarito de geracao: primeira frase do melhor trecho.

    Sem trecho recuperado, o sistema diz que nao sabe, em vez
    de inventar. Essa e a resposta certa para a pergunta 6.
    """
    if not recuperados:
        return "Não sei responder com os documentos indexados."
    melhor_texto = recuperados[0][1]
    return melhor_texto.split(".")[0].strip() + "."


def precisao_contexto(recuperados, relevantes):
    """Dos trechos trazidos, quantos sao relevantes."""
    if not recuperados:
        return 1.0
    uteis = sum(1 for fonte, _ in recuperados if fonte in relevantes)
    return uteis / len(recuperados)


def recall_contexto(recuperados, relevantes):
    """Dos trechos relevantes, quantos voltaram."""
    if not relevantes:
        return 1.0
    trazidos = {fonte for fonte, _ in recuperados}
    return len(trazidos & relevantes) / len(relevantes)


def fidelidade(resposta, recuperados):
    """Quanto da resposta esta apoiado no contexto trazido."""
    termos = palavras_conteudo(resposta)
    if not termos:
        return 1.0
    contexto = " ".join(texto for _, texto in recuperados)
    palavras = set(palavras_conteudo(contexto))
    apoiados = sum(1 for t in termos
                   if any(casa(t, p) for p in palavras))
    return apoiados / len(termos)


def correcao(resposta, gabarito):
    """Quanto do gabarito aparece na resposta."""
    termos = palavras_conteudo(gabarito)
    if not termos:
        return 1.0
    palavras = set(palavras_conteudo(resposta))
    certos = sum(1 for t in termos
                 if any(casa(t, p) for p in palavras))
    return certos / len(termos)


def avaliar(modo):
    """Roda as 5 perguntas em uma configuracao e devolve as medias."""
    chunks = montar_chunks(modo)
    print(f"Config {modo}: chunk "
          f"{'grosso, documento inteiro' if modo == 'A' else 'fino, uma frase'}"
          f", {len(chunks)} chunks, k={K}")
    somas = {"precisao": 0.0, "recall": 0.0,
             "fidelidade": 0.0, "correcao": 0.0}
    for numero, item in enumerate(PERGUNTAS, start=1):
        relevantes = (item["relevantes_a"] if modo == "A"
                      else item["relevantes_b"])
        recuperados = recuperar(item["pergunta"], chunks)
        resposta = gerar(recuperados)
        metricas = {
            "precisao": precisao_contexto(recuperados, relevantes),
            "recall": recall_contexto(recuperados, relevantes),
            "fidelidade": fidelidade(resposta, recuperados),
            "correcao": correcao(resposta, item["gabarito"]),
        }
        for chave in somas:
            somas[chave] += metricas[chave]
        fontes = [fonte for fonte, _ in recuperados]
        print(f"  pergunta {numero}: trechos={fontes} "
              f"precisao={metricas['precisao']:.2f} "
              f"recall={metricas['recall']:.2f} "
              f"fidelidade={metricas['fidelidade']:.2f} "
              f"correcao={metricas['correcao']:.2f}")
    total = len(PERGUNTAS)
    medias = {chave: valor / total for chave, valor in somas.items()}
    print(f"  MEDIA {modo}: precisao={medias['precisao']:.2f} "
          f"recall={medias['recall']:.2f} "
          f"fidelidade={medias['fidelidade']:.2f} "
          f"correcao={medias['correcao']:.2f}")
    return medias, chunks


def main():
    media_a, _ = avaliar("A")
    media_b, chunks_b = avaliar("B")

    print("Caso sem resposta no corpus:")
    recuperados = recuperar(PERGUNTA_SEM_RESPOSTA, chunks_b)
    resposta = gerar(recuperados)
    print(f"  pergunta: {PERGUNTA_SEM_RESPOSTA}")
    print(f"  trechos={[(fonte) for fonte, _ in recuperados]}")
    print(f"  resposta: {resposta}")

    print("Resposta inventada, mesmo contexto da pergunta 1:")
    contexto_q1 = recuperar(PERGUNTAS[0]["pergunta"], chunks_b)
    nota = fidelidade(RESPOSTA_INVENTADA, contexto_q1)
    print(f"  resposta: {RESPOSTA_INVENTADA}")
    print(f"  fidelidade={nota:.2f} (a resposta certa tem 1.00)")

    print("Veredito:")
    print(f"  precisao de contexto: {media_a['precisao']:.2f} "
          f"para {media_b['precisao']:.2f}")
    print(f"  recall de contexto: {media_a['recall']:.2f} "
          f"para {media_b['recall']:.2f}")
    print(f"  fidelidade: {media_a['fidelidade']:.2f} "
          f"para {media_b['fidelidade']:.2f}")
    print(f"  correcao da resposta: {media_a['correcao']:.2f} "
          f"para {media_b['correcao']:.2f}")
    if (media_b["precisao"] > media_a["precisao"]
            and media_b["correcao"] >= media_a["correcao"]):
        print("  O chunk fino melhorou a precisao sem piorar a "
              "resposta. Mudanca aprovada.")
    elif (media_b["precisao"] < media_a["precisao"]
            and media_b["correcao"] > media_a["correcao"]):
        print("  Resultado misto: a precisao caiu, a correcao "
              "subiu.")
        print("  Nao houve vitoria clara. A metrica existe para "
              "isso: decidir com numero, nao com gosto.")
    else:
        print("  Sem melhora clara. Volte o chunk e tente outra "
              "mudanca, uma por vez.")


if __name__ == "__main__":
    main()
