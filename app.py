import streamlit as st
import os
import subprocess
import json
import math

# 1. Page Configuration (Must be the very first Streamlit command)
st.set_page_config(
    page_title="University Notice Intelligence Portal",
    page_icon="None",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom Aesthetic Styles (Fixed the parameter here)
st.markdown("""
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.5rem; color: #1E293B; }
    .sub-header { font-size: 1.1rem; opacity: 0.8; margin-bottom: 2rem; color: #64748B; }
    .result-card { border-radius: 8px; padding: 1.5rem; margin-bottom: 1rem; background-color: #F8FAFC; border: 1px solid #E2E8F0; border-left: 5px solid #4F46E5; }
    .score-badge { font-family: monospace; font-size: 0.85rem; padding: 0.2rem 0.5rem; border-radius: 4px; background-color: rgba(79, 70, 229, 0.1); color: #4F46E5; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# Helper functions for mathematical rankings
def dot_product(v1, v2):
    return sum(x * y for x, y in zip(v1, v2))

def magnitude(v):
    return math.sqrt(sum(x * x for x in v))

def cosine_similarity(v1, v2):
    mag1, mag2 = magnitude(v1), magnitude(v2)
    return dot_product(v1, v2) / (mag1 * mag2) if mag1 and mag2 else 0.0

def clean_query_tokens(query):
    tokens = query.lower().split()
    stopwords = {'the', 'is', 'at', 'which', 'on', 'and', 'a', 'an', 'to', 'in', 'for', 'of', 'with', 'are', 'by'}
    return [t.strip(",.?!()\"'") for t in tokens if t not in stopwords and len(t) > 1]

# --- SIDEBAR COMPILATION ---
with st.sidebar:
    st.markdown("### Pipeline Configurations")
    download_dir = st.text_input("Downloads Directory", value="downloads")
    
    env_status = "Connected" if os.path.exists(".env") else "Missing .env"
    st.caption(f"Environment Status: **{env_status}**")
    
    st.markdown("---")
    st.markdown("### Dataset Overview")
    
    kb_loaded = False
    knowledge_base = []
    
    if os.path.exists("embedded_notices.json"):
        try:
            with open("embedded_notices.json", "r") as f:
                knowledge_base = json.load(f)
            st.metric(label="Total Searchable Chunks", value=len(knowledge_base))
            st.metric(label="Unique PDFs Indexed", value=len(set(d["filename"] for d in knowledge_base)))
            kb_loaded = True
        except Exception as e:
            st.error(f"Error reading index file: {e}")
    else:
        st.info("Pipeline index not found. Go to the Pipeline tab to build it.")

# --- MAIN APP LAYOUT (Renders Instantly - Fixed parameters here) ---
st.markdown("<div class='main-header'>University Notice Intelligence Portal</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>An intelligent local data pipeline executing automated document scraping, vision-text extraction, and hybrid semantic retrieval.</div>", unsafe_allow_html=True)

tab_search, tab_pipeline = st.tabs(["Intelligent Search Engine", "Pipeline Management"])

# --- TAB 1: RETRIEVAL INTERFACE ---
with tab_search:
    if not kb_loaded:
        st.warning("The semantic vector index file (`embedded_notices.json`) was not found. Please navigate to the **Pipeline Management** tab and run the workflow first.")
    else:
        query = st.text_input("Search anything (e.g., course codes, fee deadlines, classroom invites)...", placeholder="Type your query here...")
        
        col_alpha, col_k = st.columns([2, 1])
        with col_alpha:
            alpha = st.slider("Search Mode Balance (Alpha)", min_value=0.0, max_value=1.0, value=0.45, 
                              help="Lower values favor exact keyword match (BM25). Higher values favor conceptual meaning (Vectors).")
        with col_k:
            top_k = st.number_input("Results to retrieve", min_value=1, max_value=10, value=3)

        if query:
            # Lazy loading the model ONLY when the user searches to stop initial blank page freeze
            with st.spinner("Initializing AI text-embedding layer..."):
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer("all-MiniLM-L6-v2")
            
            with st.spinner("Scanning dense vector arrays..."):
                query_vector = model.encode(query).tolist()
                query_tokens = clean_query_tokens(query)
                
                scored_results = []
                for chunk in knowledge_base:
                    semantic_score = cosine_similarity(query_vector, chunk["embedding"])
                    matched_tokens = [t for t in query_tokens if t in chunk["keywords"]]
                    lexical_score = len(matched_tokens) / max(len(query_tokens), 1)
                    hybrid_score = (alpha * semantic_score) + ((1 - alpha) * lexical_score)
                    
                    scored_results.append({
                        "filename": chunk["filename"],
                        "text": chunk["text"],
                        "metadata": chunk["metadata"],
                        "hybrid": hybrid_score,
                        "semantic": semantic_score,
                        "lexical": lexical_score
                    })
                
                scored_results.sort(key=lambda x: x["hybrid"], reverse=True)
                top_results = scored_results[:top_k]
                
            st.markdown(f"### Top {len(top_results)} Matches")
            for idx, res in enumerate(top_results, 1):
                # Fixed parameter here as well
                st.markdown(f"""
                <div class='result-card'>
                    <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;'>
                        <strong style='font-size:1.1rem; color:#1E293B;'> {res['filename']}</strong>
                        <span class='score-badge'>Hybrid Score: {res['hybrid']:.4f}</span>
                    </div>
                    <div style='margin-bottom: 0.8rem; font-size: 0.9rem; color: #475569;'>
                        <strong>Department:</strong> {res['metadata']['department']} | 
                        <strong>Document Type:</strong> {res['metadata']['document_type']} |
                        <strong>Semantic Match:</strong> {res['semantic']:.2f} | 
                        <strong>Keyword Match:</strong> {res['lexical']:.2f}
                    </div>
                    <div style='font-style: italic; font-size: 0.95rem; line-height: 1.5; color: #334155;'>
                        "{res['text']}"
                    </div>
                </div>
                """, unsafe_allow_html=True)

# --- TAB 2: PIPELINE RUNNER ---
with tab_pipeline:
    st.markdown("### Execution Control Panel")
    st.write("Trigger your background automation files sequentially. Output logs will stream directly below.")
    
    if st.button("Execute Full Pipeline Workflow", type="primary"):
        steps = [
            {"name": "Step 1: Scraping & Downloading Notices", "script": "1_download.py"},
            {"name": "Step 2: LLM Text & Cloud Vision Processing", "script": "2_process.py"},
            {"name": "Step 3: Text Chunking & Vector Embedding Generation", "script": "3_embed.py"}
        ]
        
        progress_bar = st.progress(0)
        
        for index, step in enumerate(steps):
            st.markdown(f"### Running {step['name']}...")
            
            if not os.path.exists(step["script"]):
                st.error(f"Execution Aborted: Script file `{step['script']}` could not be located in your root directory.")
                break
                
            with st.status(f"Executing `{step['script']}` logs...", expanded=True) as status:
                process = subprocess.Popen(
                    ["python", "-u", step["script"]],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True
                )
                
                log_placeholder = st.empty()
                log_accumulator = ""
                
                while True:
                    output_line = process.stdout.readline()
                    if output_line == "" and process.poll() is not None:
                        break
                    if output_line:
                        log_accumulator += output_line
                        log_placeholder.code(log_accumulator[-4000:])
                
                rc = process.poll()
                if rc == 0:
                    status.update(label=f"Finished {step['name']}", state="complete", expanded=False)
                else:
                    status.update(label=f"Failed {step['name']}", state="error", expanded=True)
                    st.error(f"Pipeline stopped due to error return code ({rc}) in {step['script']}.")
                    break
            
            progress_bar.progress((index + 1) / len(steps))
            
        st.success("Full sequential processing pipeline successfully finalized! Index refreshed.")
        st.rerun()