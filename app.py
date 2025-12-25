"""
Smart Knowledge Base - Streamlit App (Enhanced)
Portfolio Project #1 - Day 6-7

Production-ready RAG interface with:
- Multi-format document upload
- Hybrid search + Re-ranking
- Beautiful UI with metrics
- Chat history
- Source citations
- ENHANCED: Error handling, validation, better UX
"""

import streamlit as st
import os
from pathlib import Path
import time
import traceback

# Import our RAG engine
from rag_engine import SmartKnowledgeBase

# Page config
st.set_page_config(
    page_title="🧠 Smart Knowledge Base",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .source-box {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .relevance-score {
        background: #28a745;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-weight: bold;
    }
    .error-box {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .success-box {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'kb' not in st.session_state:
    st.session_state.kb = SmartKnowledgeBase()
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'processing_error' not in st.session_state:
    st.session_state.processing_error = None

# Header
st.markdown('<div class="main-header">🧠 Smart Knowledge Base</div>', unsafe_allow_html=True)
st.markdown("**Portfolio Project #1** - Day 6-7 | Built by Rithwik Nyalam")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📁 Document Upload")
    
    # File size limits
    MAX_FILE_SIZE_MB = 10
    ALLOWED_EXTENSIONS = ['pdf', 'txt', 'docx', 'md']
    
    st.info("📋 **Supported Formats:**\n- PDF documents\n- Text files (.txt)\n- Word documents (.docx)\n- Markdown files (.md)")
    
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=ALLOWED_EXTENSIONS,
        accept_multiple_files=True,
        help=f"Maximum {MAX_FILE_SIZE_MB}MB per file"
    )
    
    if uploaded_files:
        # Validate files
        valid_files = []
        errors = []
        
        for file in uploaded_files:
            # Check file size
            file_size_mb = file.size / (1024 * 1024)
            if file_size_mb > MAX_FILE_SIZE_MB:
                errors.append(f"❌ {file.name}: Too large ({file_size_mb:.1f}MB > {MAX_FILE_SIZE_MB}MB)")
                continue
            
            # Check extension
            file_ext = file.name.split('.')[-1].lower()
            if file_ext not in ALLOWED_EXTENSIONS:
                errors.append(f"❌ {file.name}: Unsupported format (.{file_ext})")
                continue
            
            valid_files.append(file)
        
        # Show validation results
        if errors:
            for error in errors:
                st.warning(error)
        
        if valid_files:
            st.success(f"✅ {len(valid_files)} valid file(s) ready to process")
            
            if st.button("🚀 Process Documents", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                all_chunks = []
                successful_files = []
                failed_files = []
                
                for idx, file in enumerate(valid_files):
                    try:
                        # Update progress
                        progress = (idx + 1) / len(valid_files)
                        progress_bar.progress(progress)
                        status_text.text(f"Processing {file.name}...")
                        
                        # Extract text
                        text = st.session_state.kb.extract_text_from_file(file, file.name)
                        
                        if not text or len(text.strip()) < 50:
                            failed_files.append((file.name, "Document appears empty or too short"))
                            continue
                        
                        # Chunk text
                        chunks = st.session_state.kb.chunk_text(text, file.name)
                        
                        if not chunks:
                            failed_files.append((file.name, "No chunks created"))
                            continue
                        
                        all_chunks.extend(chunks)
                        successful_files.append((file.name, len(chunks)))
                        
                    except Exception as e:
                        failed_files.append((file.name, str(e)))
                        st.session_state.processing_error = traceback.format_exc()
                
                progress_bar.empty()
                status_text.empty()
                
                # Show results
                if successful_files:
                    st.markdown('<div class="success-box">', unsafe_allow_html=True)
                    st.markdown("### ✅ Successfully Processed:")
                    for fname, chunk_count in successful_files:
                        st.markdown(f"- **{fname}**: {chunk_count} chunks")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Initialize vector store
                    try:
                        with st.spinner("🔮 Creating knowledge base..."):
                            st.session_state.kb.initialize_vectorstore(all_chunks)
                            st.session_state.uploaded_files = [f[0] for f in successful_files]
                        
                        st.balloons()
                        st.success(f"🎉 Knowledge base created with {len(all_chunks)} total chunks!")
                    
                    except Exception as e:
                        st.error(f"❌ Error creating knowledge base: {str(e)}")
                        st.session_state.processing_error = traceback.format_exc()
                
                if failed_files:
                    st.markdown('<div class="error-box">', unsafe_allow_html=True)
                    st.markdown("### ⚠️ Failed to Process:")
                    for fname, error in failed_files:
                        st.markdown(f"- **{fname}**: {error}")
                    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Status
    st.subheader("📊 Status")
    if st.session_state.uploaded_files:
        st.metric("Files Loaded", len(st.session_state.uploaded_files))
        st.metric("Total Chunks", len(st.session_state.kb.chunks))
        st.metric("Queries Made", len(st.session_state.chat_history))
        
        with st.expander("📄 Uploaded Files"):
            for f in st.session_state.uploaded_files:
                st.markdown(f"- {f}")
    else:
        st.info("👈 Upload documents to get started")
    
    st.markdown("---")
    
    # Settings
    st.subheader("⚙️ Settings")
    
    top_k = st.slider(
        "Number of sources to retrieve",
        min_value=1,
        max_value=10,
        value=3,
        help="More sources = more context but slower responses"
    )
    
    show_relevance_scores = st.checkbox(
        "Show relevance scores",
        value=True,
        help="Display how relevant each source is to your query"
    )
    
    if st.button("🗑️ Clear Knowledge Base", type="secondary", use_container_width=True):
        if st.session_state.uploaded_files:
            st.session_state.kb = SmartKnowledgeBase()
            st.session_state.uploaded_files = []
            st.session_state.chat_history = []
            st.session_state.processing_error = None
            st.success("✅ Knowledge base cleared!")
            st.rerun()
        else:
            st.warning("Nothing to clear!")
    
    # Debug info
    if st.session_state.processing_error:
        with st.expander("🐛 Debug Info"):
            st.code(st.session_state.processing_error)
            if st.button("Clear Error"):
                st.session_state.processing_error = None
                st.rerun()

# Main content
if st.session_state.uploaded_files:
    # Query input
    st.markdown("### 💬 Ask Questions")
    
    query = st.text_input(
        "What would you like to know?",
        placeholder="e.g., What are the main points in the documents?",
        key="query_input",
        help="Ask anything about your uploaded documents"
    )
    
    col1, col2, col3 = st.columns([2, 1, 5])
    with col1:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    with col2:
        if st.button("🔄 Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    if search_button and query:
        if len(query.strip()) < 3:
            st.warning("⚠️ Please enter a longer query (at least 3 characters)")
        else:
            try:
                with st.spinner("🔍 Searching knowledge base..."):
                    start_time = time.time()
                    
                    # Query the knowledge base
                    result = st.session_state.kb.query(query, top_k=top_k)
                    
                    elapsed_time = time.time() - start_time
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'query': query,
                        'answer': result['answer'],
                        'sources': result['sources'],
                        'time': elapsed_time
                    })
                
                # Display results
                st.markdown("### 💡 Answer")
                st.markdown(result['answer'])
                
                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(
                        f'<div class="metric-card">⏱️ Response Time<br><b>{elapsed_time:.2f}s</b></div>',
                        unsafe_allow_html=True
                    )
                with col2:
                    st.markdown(
                        f'<div class="metric-card">📚 Sources Used<br><b>{len(result["sources"])}</b></div>',
                        unsafe_allow_html=True
                    )
                with col3:
                    if result['sources']:
                        avg_relevance = sum(s.get('relevance_score', 0) for s in result['sources']) / len(result['sources'])
                        st.markdown(
                            f'<div class="metric-card">🎯 Avg Relevance<br><b>{avg_relevance:.2f}</b></div>',
                            unsafe_allow_html=True
                        )
                
                # Sources
                st.markdown("### 📖 Sources")
                for i, source in enumerate(result['sources'], 1):
                    relevance = source.get('relevance_score', 0)
                    source_name = source.get('metadata', {}).get('source', 'Unknown')
                    
                    if show_relevance_scores:
                        header = f"Source {i}: {source_name} - Relevance: {relevance:.2f}"
                    else:
                        header = f"Source {i}: {source_name}"
                    
                    with st.expander(header):
                        st.markdown(f'<div class="source-box">', unsafe_allow_html=True)
                        st.markdown(source['text'])
                        if show_relevance_scores:
                            st.markdown(
                                f'<span class="relevance-score">Relevance: {relevance:.2f}</span>',
                                unsafe_allow_html=True
                            )
                        st.markdown('</div>', unsafe_allow_html=True)
            
            except Exception as e:
                st.error(f"❌ Error processing query: {str(e)}")
                with st.expander("🐛 Error Details"):
                    st.code(traceback.format_exc())
    
    # Chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown("### 💬 Chat History (Last 5 queries)")
        
        for item in st.session_state.chat_history[-5:][::-1]:
            with st.expander(f"Q: {item['query']} ({item['time']:.2f}s)"):
                st.markdown(f"**A:** {item['answer']}")
                if 'sources' in item:
                    st.markdown(f"*Used {len(item['sources'])} sources*")

else:
    # Welcome screen
    st.markdown("### 👋 Welcome to Smart Knowledge Base!")
    
    st.info("👈 **Get Started:** Upload documents from the sidebar")
    
    st.markdown("### ✨ Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 📄 Multi-format Support
        - PDF documents
        - Text files (.txt)
        - Word documents (.docx)
        - Markdown files (.md)
        
        #### 🔍 Advanced Search
        - Hybrid search (Vector + BM25)
        - AI-powered re-ranking
        - Semantic understanding
        - Context-aware retrieval
        """)
    
    with col2:
        st.markdown("""
        #### 🎯 Smart Answers
        - Context-aware responses
        - Source citations
        - Relevance scoring
        - Multi-source synthesis
        
        #### ⚡ Fast Performance
        - Sub-5 second responses
        - ChromaDB vector storage
        - Efficient chunking
        - Cohere re-ranking
        """)
    
    st.markdown("### 🛠️ Tech Stack")
    
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    
    with tech_col1:
        st.markdown("""
        **Backend:**
        - Python 3.10+
        - OpenAI GPT-4
        - ChromaDB
        """)
    
    with tech_col2:
        st.markdown("""
        **Search:**
        - Hybrid (Vector + BM25)
        - Cohere Re-ranking
        - Semantic Retrieval
        """)
    
    with tech_col3:
        st.markdown("""
        **Frontend:**
        - Streamlit
        - Custom CSS
        - Responsive Design
        """)
    
    st.markdown("---")
    st.markdown("**Built by Rithwik Nyalam** | [GitHub](https://github.com/nyalamrithwik-oss) | [LinkedIn](https://linkedin.com/in/rithwik-nyalam)")