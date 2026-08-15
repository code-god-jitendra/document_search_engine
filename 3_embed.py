import json
import os
import re
from sentence_transformers import SentenceTransformer

# 1. Initialize the lightweight embedding model (Runs efficiently on CPU)
print("Loading all-MiniLM-L6-v2 model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

def tokenize(text):
    """Clean and split text into unique lowercase keywords for exact-match indexing."""
    text = text.lower()
    # Remove special characters and keep alphanumeric strings (like course codes)
    tokens = re.findall(r'\b\w+\b', text)
    # Filter out basic short stop-words to keep the index light
    stopwords = {'the', 'is', 'at', 'which', 'on', 'and', 'a', 'an', 'to', 'in', 'for', 'of', 'with', 'are', 'by'}
    return [t for t in tokens if t not in stopwords]

def chunk_text(text, chunk_size=1000, overlap=200):
    """Splits text into overlapping blocks to maintain context at borders."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

# --- Main Pipeline ---
input_file = "processed_notices.json"
output_file = "embedded_notices.json"

if not os.path.exists(input_file):
    print(f"Error: {input_file} not found. Please run your processing script first.")
    exit()

with open(input_file, "r") as f:
    documents = json.load(f)

knowledge_base = []
chunk_id_counter = 0

print(f"\nStarting chunking and embedding pipeline for {len(documents)} documents...")

for doc in documents:
    filename = doc["filename"]
    metadata = doc["metadata"]
    
    # Extract structural tags from Groq metadata
    dept = metadata.get("Department", "Unknown")
    doc_type = metadata.get("Document_Type", "General Circular")
    summary = metadata.get("Summary", "")
    
    # Fallback: If it's an image scan with no raw text, use the summary as the text block
    raw_content = doc["content"]
    if raw_content == "[Scanned Image Document]" or len(raw_content) < 40:
        text_to_chunk = f"Summary: {summary}"
    else:
        text_to_chunk = raw_content

    # Break text into 1000-character segments
    text_chunks = chunk_text(text_to_chunk, chunk_size=1000, overlap=200)
    
    print(f"Processing: {filename} ({len(text_chunks)} chunks)")
    
    for i, chunk in enumerate(text_chunks):
        # Inject context header directly into the text string to maximize search similarity
        context_injected_text = (
            f"Department: {dept} | "
            f"Document Type: {doc_type} | "
            f"Title: {filename} | "
            f"Content: {chunk}"
        )
        
        # Generate semantic vector (384 dimensions)
        vector_embedding = model.encode(context_injected_text).tolist()
        
        # Extract keywords for the exact-match lexical layer
        keywords = list(set(tokenize(context_injected_text)))
        
        # Assemble unified search payload
        chunk_record = {
            "chunk_id": chunk_id_counter,
            "filename": filename,
            "text": context_injected_text,
            "embedding": vector_embedding,
            "keywords": keywords,
            "metadata": {
                "department": dept,
                "document_type": doc_type,
                "action_dates": metadata.get("Action_Dates", [])
            }
        }
        
        knowledge_base.append(chunk_record)
        chunk_id_counter += 1

# Save the unified dataset
with open(output_file, "w") as f:
    json.dump(knowledge_base, f)

print(f"\nStep 2 Complete! Generated {len(knowledge_base)} embedded vectors.")
print(f"Data saved successfully to {output_file}")