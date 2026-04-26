import streamlit as st
import numpy as np
import pickle
import ollama

# ----------------------
# Page configuration
# ----------------------
st.set_page_config(page_title="ML Interview Chatbot", page_icon="🤖", layout="centered")

# ----------------------
# Custom CSS for styling
# ----------------------
st.markdown("""
    <style>
    body {
        background-color: #f5f7fa;
    }

    .chat-user {
        background-color: #d1e7ff;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
        text-align: right;
    }

    .chat-bot {
        background-color: #e8e8e8;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
        text-align: left;
    }

    .title {
        text-align: center;
        font-size: 32px;
        font-weight: bold;
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------
# Title
# ----------------------
st.markdown('<p class="title">ML Interview Preparation Chatbot</p>', unsafe_allow_html=True)

# ----------------------
# Cosine similarity
# ----------------------
def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# ----------------------
# Load embeddings
# ----------------------
pickle_file = r"C:\Users\mdali\OneDrive\ドキュメント\Generative ai\ML interview assisstant bot\interview.pkl"

with open(pickle_file, "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
doc_embeddings = data["embeddings"]

# ----------------------
# Chat history
# ----------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ----------------------
# Input box
# ----------------------
user_query = st.text_input("Ask your ML question (type 'exit' to stop):")

if user_query:

    if user_query.lower() == "exit":
        st.warning("Chat ended. Refresh page to start again.")
        st.stop()

    # Embedding
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=user_query
    )
    query_embedding = response["embedding"]

    # Similarity search
    similarities = [
        cosine_similarity(query_embedding, emb)
        for emb in doc_embeddings
    ]

    k = 3
    top_k_indices = np.argsort(similarities)[-k:][::-1]
    retrieved_chunks = [chunks[i] for i in top_k_indices]

    combined_context = "\n---\n".join(retrieved_chunks)

    # Prompt
    prompt = f"""
Using the context below,  answer the questions. only include information that directly answer the query

Context:
{combined_context}

Question:
{user_query}

Answer:
"""

    output = ollama.generate(
        model="gemma3:1b",
        prompt=prompt,
        options={"temperature": 0.1}
    )

    answer = output["response"]

    st.session_state.chat_history.append(("user", user_query))
    st.session_state.chat_history.append(("bot", answer))

# ----------------------
# Display chat history
# ----------------------
for role, msg in st.session_state.chat_history:
    if role == "user":
        st.markdown(f'<div class="chat-user">🧑 {msg}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bot">🤖 {msg}</div>', unsafe_allow_html=True)

# ----------------------
# Clear button
# ----------------------
if st.button("Clear Chat"):
    st.session_state.chat_history = []
    st.experimental_rerun()
