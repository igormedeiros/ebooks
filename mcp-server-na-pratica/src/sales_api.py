# cria uma API interna para as operacoes CRUD de clientes, carros e vendas
from setup_db import create_database
import sqlite3

# tabelas: clientes, carros, vendas
def add_customer(name, email, phone):
    conn = sqlite3.connect('car_dealership.db')
    cursor = conn.cursor()
    cursor.execute('INSERT INTO customers (name, email, phone) VALUES (?, ?, ?)', (name, email, phone))
    conn.commit()
    conn.close()

def get_customers():
    conn = sqlite3.connect('car_dealership.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM customers')
    customers = cursor.fetchall()
    conn.close()
    return customers


def add_car(make, model, year, price):
    conn = sqlite3.connect('car_dealership.db')
    cursor = conn.cursor()
    cursor.execute('INSERT INTO cars (make, model, year, price) VALUES (?, ?, ?, ?)', (make, model, year, price))
    conn.commit()
    conn.close()


def get_cars():
    conn = sqlite3.connect('car_dealership.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM cars')
    cars = cursor.fetchall()
    conn.close()
    return cars


def add_sale(customer_id, car_id, sale_date):
    conn = sqlite3.connect('car_dealership.db')
    cursor = conn.cursor()
    cursor.execute('INSERT INTO sales (customer_id, car_id, sale_date) VALUES (?, ?, ?)', (customer_id, car_id, sale_date))
    conn.commit()
    conn.close()


def get_sales():
    conn = sqlite3.connect('car_dealership.db')
    cursor = conn.cursor()
    cursor.execute('''
        SELECT sales.id, customers.name, cars.make, cars.model, sales.sale_date
        FROM sales
        JOIN customers ON sales.customer_id = customers.id
        JOIN cars ON sales.car_id = cars.id
    ''')

    sales = cursor.fetchall()
    conn.close()
    return sales