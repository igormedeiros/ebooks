# server.py
from mcp.server.fastmcp import FastMCP, Context

from config import DB_FILE
from sales_api import add_car, add_customer, add_sale, get_cars, get_customers, get_sales
from setup_db import create_database

# Create an MCP server
mcp = FastMCP("mcp-loja")


@mcp.tool()
async def new_database(context: Context):
    """
    Cria o banco de dados e as tabelas necessárias.
    Esta função inicializa o banco de dados SQLite e cria todas as tabelas
    necessárias para o sistema de loja de carros (clientes, carros e vendas).
    Retorna:
    Exemplo:
        new_database()
    """

    create_database(DB_FILE)
    result = "Banco de dados e tabelas criados com sucesso!"
    await context.info(result)
    return result


@mcp.tool()
async def create_customer(name: str, email: str, phone: str, context: Context):
    """
    Cria um novo cliente no sistema.
    Argumentos:
        name (str): Nome completo do cliente
        email (str): Endereço de email válido do cliente
        phone (str): Número de telefone do cliente (formato livre)
    Retorna:
        str: Mensagem confirmando a criação do cliente
    Exemplo:
        create_customer("João Silva", "joao@email.com", "11999999999")
    """

    add_customer(name, email, phone)
    result = f"Cliente '{name}' criado com sucesso!"
    await context.info(result)
    return result


@mcp.tool()
async def list_customers(context: Context):
    """
    Lista todos os clientes cadastrados no sistema.
    Esta função recupera e exibe todos os clientes do banco de dados,
    mostrando ID, nome, email e telefone de cada um.
    Retorna:
        str: Lista formatada de todos os clientes ou mensagem informando que não há clientes
    Exemplo:
        list_customers()
    """

    customers = get_customers()

    if not customers:
        result = "Nenhum cliente encontrado."
        await context.info(result)
        return result

    customer_list = []

    for customer in customers:
        customer_info = f"ID: {customer[0]}, Nome: {customer[1]}, Email: {customer[2]}, Telefone: {customer[3]}"
        customer_list.append(customer_info)
        await context.debug(f"Cliente encontrado: {customer_info}")
    result = "\n".join(customer_list)
    await context.info(f"Total de {len(customer_list)} clientes encontrados")
    return result


@mcp.tool()
async def create_car(make: str, model: str, year: int, price: float, context: Context):
    """
    Cria um novo carro no estoque da loja.

    Argumentos:
        make (str): Marca do carro (ex: Toyota, Honda, Ford)
        model (str): Modelo do carro (ex: Corolla, Civic, Focus)
        year (int): Ano de fabricação do carro (ex: 2023)
        price (float): Preço do carro em reais (ex: 45000.00)

    Retorna:
        str: Mensagem confirmando a criação do carro

    Exemplo:
        create_car("Toyota", "Corolla", 2023, 85000.00)

    """

    add_car(make, model, year, price)
    result = f"Carro '{make} {model}' criado com sucesso!"
    await context.info(result)
    return result


@mcp.tool()
async def list_cars(context: Context):
    """
    Lista todos os carros disponíveis no estoque da loja.
    Esta função recupera e exibe todos os carros do banco de dados,
    mostrando ID, marca, modelo, ano e preço de cada veículo.
    Retorna:

        str: Lista formatada de todos os carros ou mensagem informando que não há carros

    Exemplo:
        list_cars()

    """

    cars = get_cars()

    if not cars:
        result = "Nenhum carro encontrado."
        await context.info(result)
        return result

    car_list = []

    for car in cars:
        car_info = f"ID: {car[0]}, Marca: {car[1]}, Modelo: {car[2]}, Ano: {car[3]}, Preço: {car[4]}"

        car_list.append(car_info)
        await context.debug(f"Carro encontrado: {car_info}")
    result = "\n".join(car_list)
    await context.info(f"Total de {len(car_list)} carros encontrados")
    return result


@mcp.tool()
async def create_sale(customer_id: int, car_id: int, sale_date: str, context: Context):
    """
    Registra uma nova venda no sistema.
    Argumentos:
        customer_id (int): ID do cliente que está comprando (deve existir na tabela de clientes)
        car_id (int): ID do carro sendo vendido (deve existir na tabela de carros)
        sale_date (str): Data da venda no formato YYYY-MM-DD (ex: "2024-01-15")

    Retorna:
        str: Mensagem confirmando o registro da venda

    Exemplo:
        create_sale(1, 2, "2024-01-15")
    """

    add_sale(customer_id, car_id, sale_date)
    result = f"Venda criada com sucesso para o cliente ID {customer_id} e carro ID {car_id} na data {sale_date}!"
    await context.info(result)
    return result


@mcp.tool()
async def list_sales(context: Context):
    """
    Lista todas as vendas realizadas na loja.
    Esta função recupera e exibe todas as vendas do banco de dados,
    mostrando ID da venda, nome do cliente, carro vendido e data da venda.

    Retorna:
        str: Lista formatada de todas as vendas ou mensagem informando que não há vendas

    Exemplo:
        list_sales()
    """

    sales = get_sales()

    if not sales:
        result = "Nenhuma venda encontrada."
        await context.info(result)
        return result

    sales_list = []

    for sale in sales:
        sale_info = f"ID: {sale[0]}, Cliente: {sale[1]}, Carro: {sale[2]} {sale[3]}, Data da Venda: {sale[4]}"
        sales_list.append(sale_info)
        await context.debug(f"Venda encontrada: {sale_info}")

    result = "\n".join(sales_list)
    await context.info(f"Total de {len(sales_list)} vendas encontradas")
    return result


@mcp.tool()
async def list_tools(context: Context):
    """
    Lista todas as ferramentas (tools) disponíveis neste servidor MCP.
    Esta função fornece uma visão geral de todas as funcionalidades disponíveis
    no servidor MCP da loja de carros, incluindo exemplos de uso.

    Retorna:
        str: Lista detalhada de todas as ferramentas disponíveis com exemplos

    Exemplo:
        list_tools()
    """

    tools_info = [
        "Ferramentas disponíveis no servidor MCP-Loja:",
        "",
        "new_database() - Cria o banco de dados e as tabelas necessárias",
        "create_customer(name, email, phone) - Cria um novo cliente",
        "list_customers() - Lista todos os clientes cadastrados",
        "create_car(make, model, year, price) - Cria um novo carro",
        "list_cars() - Lista todos os carros disponíveis",
        "create_sale(customer_id, car_id, sale_date) - Cria uma nova venda",
        "list_sales() - Lista todas as vendas realizadas",
        "list_tools() - Mostra esta lista de ferramentas",
        "",
        "Para usar uma ferramenta, chame-a pelo nome seguido dos parâmetros necessários.",
        "Exemplo: create_customer('João Silva', 'joao@email.com', '11999999999')",
    ]

    result = "\n".join(tools_info)
    await context.info("Listando todas as ferramentas disponíveis")
    return result


if __name__ == "__main__":
    mcp.run(transport="stdio")  # Run the server transport protocol STDIO