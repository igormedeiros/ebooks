# adicione um controller CLI com typer para operações CRUD de clientes, carros e vendas

from sales_api import add_car, add_customer, add_sale, get_cars, get_sales, get_customers
from setup_db import create_database
import typer
from config import DB_FILE

app = typer.Typer()

@app.command()
def new_database():
    """Cria o banco de dados e as tabelas necessárias."""
    create_database(DB_FILE)
    print("Banco de dados e tabelas criados com sucesso!")

@app.command()
def create_customer(name: str, email: str, phone: str):
    """Cria um novo cliente."""
    add_customer(name, email, phone)
    typer.echo(f"Cliente '{name}' criado com sucesso!")


@app.command()
def list_customers():
    """Lista todos os clientes."""
    customers = get_customers()
    if not customers:
        typer.echo("Nenhum cliente encontrado.")
        return

    for customer in customers:
        typer.echo(f"ID: {customer[0]}, Nome: {customer[1]}, Email: {customer[2]}, Telefone: {customer[3]}")

@app.command()
def create_car(make: str, model: str, year: int, price: float):
    """Cria um novo carro."""
    add_car(make, model, year, price)
    typer.echo(f"Carro '{make} {model}' criado com sucesso!")


@app.command()
def list_cars():
    """Lista todos os carros."""
    cars = get_cars()
    if not cars:
        typer.echo("Nenhum carro encontrado.")
        return
    for car in cars:
        typer.echo(f"ID: {car[0]}, Marca: {car[1]}, Modelo: {car[2]}, Ano: {car[3]}, Preço: {car[4]}")


@app.command()
def create_sale(customer_id: int, car_id: int, sale_date: str):
    """Cria uma nova venda."""
    add_sale(customer_id, car_id, sale_date)
    typer.echo(f"Venda criada com sucesso para o cliente ID {customer_id} e carro ID {car_id} na data {sale_date}!")


@app.command()
def list_sales():
    """Lista todas as vendas."""
    sales = get_sales()
    if not sales:
        typer.echo("Nenhuma venda encontrada.")
        return

    for sale in sales:
        typer.echo(f"ID: {sale[0]}, Cliente: {sale[1]}, Carro: {sale[2]} {sale[3]}, Data da Venda: {sale[4]}")
  

if __name__ == "__main__":
    app()