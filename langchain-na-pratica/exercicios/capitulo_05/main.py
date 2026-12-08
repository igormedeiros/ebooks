# exercicios/capitulo_05/main.py
# Exemplo mínimo de agente com busca na internet, no mesmo padrão do
# exercicio_1 deste capítulo. Precisa de GOOGLE_API_KEY e TAVILY_API_KEY no .env.
# O LLM e o agente só são criados dentro de main(), depois da checagem das
# chaves, para o script avisar que faltam as chaves em vez de quebrar na importação.
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def main():
    if not os.getenv("GOOGLE_API_KEY") or not os.getenv("TAVILY_API_KEY"):
        print("Faltam GOOGLE_API_KEY e TAVILY_API_KEY no .env. Copie o .env.sample para .env e preencha.")
        return
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    search_tool = TavilySearch(
        max_results=2,
        description="Uma ferramenta de busca para encontrar informações na internet sobre eventos atuais, pessoas, lugares ou empresas.",
    )
    tools = [search_tool]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Você é um assistente prestativo."),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    response = agent_executor.invoke(
        {"input": "Qual foi o filme vencedor do Oscar de Melhor Filme em 2024?"}
    )
    print(f"\n< Resposta Final: {response['output']}")


if __name__ == "__main__":
    main()
