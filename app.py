
import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load precomputed document embeddings
embeddings = np.load("embeddings.npy")

# Load documents
with open("documents.txt", "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

def retrieve_top_k(query_embedding, embeddings, k=10):
    similarities = cosine_similarity(
        query_embedding.reshape(1, -1),
        embeddings
    )[0]

    top_k_indices = similarities.argsort()[-k:][::-1]

    results = []
    for i in top_k_indices:
        results.append((documents[i], float(similarities[i])))

    return results

# Placeholder query embedding (random demo)
def get_query_embedding(query):
    return np.random.rand(embeddings.shape[1]).astype(np.float32)

st.title("Information Retrieval using Document Embeddings")

query = st.text_input("Enter your query:")

if st.button("Search"):
    query_embedding = get_query_embedding(query)
    results = retrieve_top_k(query_embedding, embeddings, k=10)

    st.write("### Top 10 Relevant Documents:")
    for doc, score in results:
        st.write(f"- **{doc}** (Score: {score:.4f})")
