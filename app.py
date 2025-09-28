import streamlit as st
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.llama_cpp import LlamaCPP
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# --- Configuração da Página Streamlit ---
st.set_page_config(
    page_title="Agente de IA: Meditação e Psicadélicos",
    page_icon="🧘",
    layout="centered",
    initial_sidebar_state="auto",
)

st.title("Agente de IA sobre Meditação e Psicadélicos")
st.caption("Faça perguntas sobre a sinergia, investigação e práticas relacionadas.")

# --- Inicialização do Chat ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Olá! Como posso ajudar a explorar a ligação entre meditação e psicadélicos?"}
    ]

# --- Carregamento do Motor de Consulta (com cache) ---
@st.cache_resource
def setup_query_engine():
    PERSIST_DIR = "./storage"
    MODEL_PATH = "/app/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

    try:
        llm = LlamaCPP(
            model_path=MODEL_PATH,
            temperature=0.1,
            max_new_tokens=1024,
            context_window=4096,
            model_kwargs={"n_gpu_layers": -1},
            verbose=False,
        )
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

        Settings.llm = llm
        Settings.embed_model = embed_model
        
        db = chromadb.PersistentClient(path=PERSIST_DIR)
        chroma_collection = db.get_collection("meditation_psychedelics")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        
        return index.as_query_engine(streaming=True)
    except Exception as e:
        st.error(f"Erro ao carregar o modelo ou o índice: {e}")
        st.warning("Certifique-se de que executou 'python ingest.py' primeiro e que o caminho para o modelo está correto.")
        return None

query_engine = setup_query_engine()

# --- Lógica do Chat ---
# Exibe o histórico de mensagens
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Aceita a entrada do utilizador
if prompt := st.chat_input("Qual é a sua pergunta?"):
    if query_engine:
        # Adiciona a mensagem do utilizador ao histórico
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Gera e exibe a resposta do assistente
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # Faz a consulta ao motor RAG
            streaming_response = query_engine.query(prompt)
            
            # Processa a resposta em streaming
            for text in streaming_response.response_gen:
                full_response += text
                response_placeholder.markdown(full_response + "▌")
            
            response_placeholder.markdown(full_response)
        
        # Adiciona a resposta do assistente ao histórico
        st.session_state.messages.append({"role": "assistant", "content": full_response})