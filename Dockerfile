# Usa uma imagem base Python slim, ideal para CPU
FROM python:3.11-slim

# Define o diretório de trabalho dentro do contentor
WORKDIR /app

# Instala dependências do sistema necessárias para compilar llama-cpp-python (para CPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Copia o ficheiro de requisitos primeiro para aproveitar o cache do Docker
COPY requirements.txt .

# Instala as dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copia o resto do código da aplicação
COPY . .

# Expõe a porta que o Streamlit irá usar
EXPOSE 8501

# Define o comando para executar a aplicação Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]