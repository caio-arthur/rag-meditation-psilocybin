import os
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.llama_cpp import LlamaCPP
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# --- Configuração ---
DATA_DIR = "./data"
PERSIST_DIR = "./storage"
MODEL_PATH = "/app/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

def main():
    # 1. Configurar LLM e Modelo de Embedding
    # Utiliza LlamaCPP para carregar o modelo GGUF localmente
    llm = LlamaCPP(
        model_path=MODEL_PATH,
        temperature=0.1,
        max_new_tokens=512,
        context_window=4096,
        model_kwargs={"n_gpu_layers": -1}, # Descarrega todas as camadas para a GPU
        verbose=True,
    )

    # Utiliza um modelo de embedding de alto desempenho que corre localmente
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    # Configurações globais para LlamaIndex
    Settings.llm = llm
    Settings.embed_model = embed_model

    # 2. Carregar Documentos
    # SimpleDirectoryReader carrega todos os ficheiros do diretório especificado
    # A utilização de `PyMuPDFReader` é implícita para PDFs se instalado
    print("A carregar documentos...")
    reader = SimpleDirectoryReader(input_dir=DATA_DIR)
    documents = reader.load_data()
    print(f"Carregados {len(documents)} documentos.")

    # 3. Dividir Documentos em Nós (Chunking)
    # SentenceSplitter é uma estratégia robusta para dividir texto
    node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=100)
    
    # 4. Configurar o Armazenamento de Vetores (ChromaDB)
    # Cria um cliente ChromaDB que irá persistir os dados no disco
    db = chromadb.PersistentClient(path=PERSIST_DIR)
    chroma_collection = db.get_or_create_collection("meditation_psychedelics")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 5. Criar o Índice
    # VectorStoreIndex processa os documentos (chunking, embedding) e armazena-os
    print("A indexar documentos... Este processo pode demorar algum tempo.")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        node_parser=node_parser,
        show_progress=True,
    )
    
    # O índice é automaticamente persistido pelo cliente ChromaDB
    print(f"Indexação concluída. O índice está guardado em '{PERSIST_DIR}'.")

if __name__ == "__main__":
    main()