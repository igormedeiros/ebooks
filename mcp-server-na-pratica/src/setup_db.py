# cria um banco sqllite com clientes de uma loja de carros
import os
import sqlite3
  

def create_database(db_file):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    # Criação da tabela de clientes
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            phone TEXT NOT NULL
        )
''')

    # Criação da tabela de carros
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS cars (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            make TEXT NOT NULL,
            model TEXT NOT NULL,
            year INTEGER NOT NULL,
            price REAL NOT NULL
 )
    ''')

    # Criação da tabela de vendas
    cursor.execute('''
            CREATE TABLE IF NOT EXISTS sales (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id INTEGER NOT NULL,
                    car_id INTEGER NOT NULL,
                    sale_date TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(id),
                    FOREIGN KEY (car_id) REFERENCES cars(id)
            )
    '''
    )

    conn.commit()
    conn.close()

if __name__ == "__main__":
    DB_FILE = os.path.join(os.path.dirname(__file__), "car_dealership.db")
    create_database(DB_FILE)
    print(f"Banco de dados '{DB_FILE}' criado com sucesso!")