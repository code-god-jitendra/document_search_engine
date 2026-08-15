import json
import os
import math
from sentence_transformers import SentenceTransformer

# 1. Initialize the same embedding model
print("Initializing search engine layers...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load the knowledge base
input_file = "embedded_notices.json"
if not os.path.exists(input_file):
    print(f"Error: {input_file} not found. Run your embedding script first.")
    exit()

with open(input_file, "r") as f:
    knowledge_base = json.load(f)

def dot_product(v1, v2):
    """Calculates dot product between two vectors."""
    return sum(x * y for x, y in zip(v1, v2))

def magnitude(v):
    """Calculates magnitude of a vector."""
    return math.sqrt(sum(x * x for x in v))

def cosine_similarity(v1, v2):
    """Computes semantic similarity score between two dense vectors."""
    mag1 = magnitude(v1)
    mag2 = magnitude(v2)
    if not mag1 or not mag2:
        return 0.0
    return dot_product(v1, v2) / (mag1 * mag2)

def clean_query_tokens(query):
    """Tokenizes search query to match against document keyword indices."""
    tokens = query.lower().split()
    stopwords = {'the', 'is', 'at', 'which', 'on', 'and', 'a', 'an', 'to', 'in', 'for', 'of', 'with', 'are', 'by'}
    return [t.strip(",.?!()\"'") for t in tokens if t not in stopwords and len(t) > 1]

def hybrid_search(query, alpha=0.5, top_k=3):
    """
    Performs hybrid search matching.
    alpha = 0.5 balances keywords and semantics equally.
    alpha > 0.5 weights heavily toward semantic meaning.
    alpha < 0.5 weights heavily toward exact keyword matches.
    """
    # Generate vector embedding for the incoming query
    query_vector = model.encode(query).tolist()
    query_tokens = clean_query_tokens(query)
    
    scored_results = []
    
    for chunk in knowledge_base:
        # Pass 1: Semantic Dense Vector Scoring
        semantic_score = cosine_similarity(query_vector, chunk["embedding"])
        
        # Pass 2: Keyword Match Scoring (BM25 Approximation via Token Intersection)
        matched_tokens = [t for t in query_tokens if t in chunk["keywords"]]
        lexical_score = len(matched_tokens) / max(len(query_tokens), 1)
        
        # Combined Weighted Hybrid Score
        hybrid_score = (alpha * semantic_score) + ((1 - alpha) * lexical_score)
        
        scored_results.append({
            "filename": chunk["filename"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "semantic_score": round(semantic_score, 4),
            "lexical_score": round(lexical_score, 4),
            "hybrid_score": round(hybrid_score, 4)
        })
    
    # Sort descending based on unified hybrid metric
    scored_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return scored_results[:top_k]

# --- Interactive Terminal UI ---
print("\n--- University Portal Search Engine Initialized ---")
print("Type 'exit' to quit.")

while True:
    user_query = input("\nEnter your search query: ").strip()
    if user_query.lower() == 'exit':
        break
    if not user_query:
        continue
        
    print(f"\nSearching for: '{user_query}'...")
    results = hybrid_search(user_query, alpha=0.45, top_k=3) # Slightly prioritized keyword exact-matches
    
    print("\n" + "="*50 + "\nTOP SEARCH RESULTS\n" + "="*50)
    for idx, res in enumerate(results, 1):
        print(f"\n[{idx}] Document: {res['filename']}")
        print(f"    Department: {res['metadata']['department']} | Document Type: {res['metadata']['document_type']}")
        print(f"    Scores -> Hybrid: {res['hybrid_score']} (Semantic: {res['semantic_score']}, Lexical: {res['lexical_score']})")
        print(f"    Snippet: {res['text'][:300]}...")
        print("-" * 50)