# capitulo_10/exercicio_1/main.py
# Assistente de Viagem Inteligente: agente com busca na internet (Tavily) e
# ferramentas customizadas de orçamento.
#
# Correções em relação ao bloco do manuscrito (capítulo 10):
# - `TavilySearchResults` não existe no langchain-tavily 0.2.10; o correto é
#   `TavilySearch`.
# - O `@tool` estava decorando métodos de uma classe, o que quebra na hora
#   de o agente chamar a ferramenta (o `self` virava argumento). Aqui as
#   ferramentas são funções de módulo, com o orçamento num dicionário
#   compartilhado.
# - Modelo atualizado de gemini-1.5-flash para gemini-2.5-flash, como no
#   resto dos capítulos 7 a 10.
#
# Precisa de GOOGLE_API_KEY e TAVILY_API_KEY no .env.
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool

# Carregar variáveis de ambiente
load_dotenv()

# --- Ferramentas ---
# O LLM e o agente só são criados dentro de build_agent_executor(), depois
# da checagem das chaves em main(), para o script avisar que faltam as
# chaves em vez de quebrar na importação.

# Ferramenta de busca na internet
def build_search_tool():
    return TavilySearch(
        max_results=3,
        description="Uma ferramenta de busca para encontrar informações na internet sobre destinos de viagem, clima, atrações, etc.",
    )


# Orçamento da viagem, guardado em memória e compartilhado pelas ferramentas
orcamento = {}


@tool
def adicionar_item_orcamento(item: str, custo: float) -> str:
    """
    Adiciona um item e seu custo ao orçamento de viagem.
    Útil para planejar gastos.
    Exemplo: adicionar_item_orcamento("Passagem Aérea", 1500.00)
    """
    orcamento[item] = orcamento.get(item, 0.0) + custo
    return f"Item '{item}' com custo de R${custo:.2f} adicionado ao orçamento. Orçamento atual: {orcamento}"


@tool
def ver_orcamento_total() -> str:
    """
    Retorna o total do orçamento de viagem e a lista de itens.
    """
    total = sum(orcamento.values())
    if not orcamento:
        return "O orçamento de viagem está vazio."
    return f"Orçamento total: R${total:.2f}. Itens: {orcamento}"


def build_agent_executor():
    search_tool = build_search_tool()
    tools = [search_tool, adicionar_item_orcamento, ver_orcamento_total]

    # --- LLM ---
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # --- Prompt do Agente ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Você é um assistente de planejamento de viagens. Use as ferramentas disponíveis para ajudar o usuário a planejar sua viagem, pesquisar informações e gerenciar o orçamento. Seja prestativo e informativo."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    # --- Agente e Executor ---
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


# --- Execução ---
if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY") or not os.getenv("TAVILY_API_KEY"):
        print("Faltam GOOGLE_API_KEY e TAVILY_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        raise SystemExit(1)

    agent_executor = build_agent_executor()
    print("Assistente de Viagem pronto! Como posso ajudar a planejar sua próxima aventura?")

    perguntas = [
        "Qual o clima em Paris em agosto?",
        "Quais são as principais atrações turísticas em Roma?",
        "Adicione 'Passagem Aérea' com custo de 2500.00 ao orçamento.",
        "Adicione 'Hospedagem' com custo de 1200.00 ao orçamento.",
        "Qual o meu orçamento total até agora?",
        "Preciso de ideias para uma viagem de aventura na América do Sul.",
        "Qual o custo de um jantar em um restaurante médio em Tóquio?",
        "Qual o meu orçamento total?",
    ]

    for pergunta in perguntas:
        print(f"\n> Pergunta: {pergunta}")
        response = agent_executor.invoke({"input": pergunta})
        print(f"\n< Resposta Final: {response['output']}")
