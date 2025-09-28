# Usa uma imagem base oficial da NVIDIA com o CUDA Toolkit de desenvolvimento
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

# Define o diretório de trabalho
WORKDIR /app

# Instala dependências do sistema, incluindo git, Python e Ninja
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    git \
    python3.11 \
    python3-pip \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Copia o ficheiro de requisitos primeiro para aproveitar o cache
COPY requirements.txt .

# Define os argumentos de compilação para habilitar a aceleração via GPU
ARG CMAKE_ARGS="-DGGML_CUDA=on"
ENV CMAKE_ARGS=${CMAKE_ARGS}

# Instala as dependências Python
RUN python3.11 -m pip install --no-cache-dir -r requirements.txt

# Copia o resto do código da aplicação
COPY . .

# Expõe a porta que o Streamlit irá usar
EXPOSE 8501

# Define o comando para executar a aplicação Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]