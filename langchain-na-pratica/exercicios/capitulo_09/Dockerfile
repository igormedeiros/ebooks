FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY exercicio_1/main.py ./hello_world_prod.py
CMD ["python", "hello_world_prod.py"]
