"""
Smart Knowledge Base - RAG Engine
Portfolio Project #1 - Day 6

Advanced RAG system combining:
- Multi-format document ingestion (PDF, TXT, DOCX, MD)
- Hybrid search (Vector + BM25 keyword search)
- Cohere re-ranking
- ChromaDB for vector storage
- GPT-4 answer generation
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from rank_bm25 import BM25Okapi
import cohere
import numpy as np
from typing import List, Dict, Optional
from io import BytesIO

# Import PyPDF2 correctly for version 2.12.1
import PyPDF2
import docx

load_dotenv()

class SmartKnowledgeBase:
    """
    Production RAG system combining:
    - Multi-format document ingestion
    - Hybrid search (vector + BM25)
    - Cohere re-ranking
    - ChromaDB for vector storage
    """
    
    def __init__(self):
        # Initialize clients
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.cohere_client = cohere.Client(os.getenv("COHERE_API_KEY"))
        self.chroma_client = chromadb.Client()
        
        # Storage
        self.collection = None
        self.chunks = []
        self.bm25 = None
        self.doc_metadata = []
    
    def extract_text_from_file(self, file_obj, filename: str) -> str:
        """Extract text from various file formats"""
        try:
            if filename.endswith('.txt') or filename.endswith('.md'):
                return file_obj.read().decode('utf-8')
            
            elif filename.endswith('.pdf'):
                pdf_reader = PyPDF2.PdfReader(BytesIO(file_obj.read()))
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
            
            elif filename.endswith('.docx'):
                doc = docx.Document(BytesIO(file_obj.read()))
                return "\n".join([paragraph.text for paragraph in doc.paragraphs])
            
            else:
                raise ValueError(f"Unsupported file type: {filename}")
        
        except Exception as e:
            raise Exception(f"Error extracting text from {filename}: {str(e)}")
    
    def chunk_text(self, text: str, source: str, chunk_size: int = 500) -> List[Dict]:
        """
        Chunk text into smaller pieces with metadata
        Uses sentence-based chunking with overlap
        """
        sentences = text.split('. ')
        chunks_with_metadata = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks_with_metadata.append({
                        'text': current_chunk.strip(),
                        'source': source,
                        'char_count': len(current_chunk)
                    })
                current_chunk = sentence + ". "
        
        # Add the last chunk
        if current_chunk:
            chunks_with_metadata.append({
                'text': current_chunk.strip(),
                'source': source,
                'char_count': len(current_chunk)
            })
        
        return chunks_with_metadata
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings using OpenAI"""
        response = self.openai_client.embeddings.create(
            model="text-embedding-ada-002",
            input=texts
        )
        return [item.embedding for item in response.data]
    
    def initialize_vectorstore(self, chunks_with_metadata: List[Dict]):
        """Initialize ChromaDB and BM25 with chunks"""
        # Store chunks and metadata
        self.chunks = [chunk['text'] for chunk in chunks_with_metadata]
        self.doc_metadata = chunks_with_metadata
        
        # Create ChromaDB collection
        try:
            self.chroma_client.delete_collection("knowledge_base")
        except:
            pass
        
        self.collection = self.chroma_client.create_collection("knowledge_base")
        
        # Create embeddings
        embeddings = self.create_embeddings(self.chunks)
        
        # Add to ChromaDB
        self.collection.add(
            embeddings=embeddings,
            documents=self.chunks,
            ids=[f"doc_{i}" for i in range(len(self.chunks))],
            metadatas=chunks_with_metadata
        )
        
        # Initialize BM25
        tokenized_chunks = [chunk.lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
    
    def vector_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Semantic search using ChromaDB"""
        query_embedding = self.create_embeddings([query])[0]
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        return [{
            'text': doc,
            'metadata': meta,
            'score': 1 - dist  # Convert distance to similarity
        } for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )]
    
    def keyword_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Keyword search using BM25"""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        return [{
            'text': self.chunks[i],
            'metadata': self.doc_metadata[i],
            'score': scores[i]
        } for i in top_indices]
    
    def hybrid_search(self, query: str, top_k: int = 10, 
                     vector_weight: float = 0.7) -> List[Dict]:
        """
        Combine vector and keyword search
        Uses weighted combination of scores
        """
        # Get results from both methods
        vector_results = self.vector_search(query, top_k)
        keyword_results = self.keyword_search(query, top_k)
        
        # Normalize scores
        def normalize_scores(results):
            scores = [r['score'] for r in results]
            min_score = min(scores) if scores else 0
            max_score = max(scores) if scores else 1
            range_score = max_score - min_score if max_score > min_score else 1
            
            for r in results:
                r['normalized_score'] = (r['score'] - min_score) / range_score
            return results
        
        vector_results = normalize_scores(vector_results)
        keyword_results = normalize_scores(keyword_results)
        
        # Combine results
        combined = {}
        for r in vector_results:
            key = r['text']
            combined[key] = {
                'text': r['text'],
                'metadata': r['metadata'],
                'score': r['normalized_score'] * vector_weight
            }
        
        for r in keyword_results:
            key = r['text']
            if key in combined:
                combined[key]['score'] += r['normalized_score'] * (1 - vector_weight)
            else:
                combined[key] = {
                    'text': r['text'],
                    'metadata': r['metadata'],
                    'score': r['normalized_score'] * (1 - vector_weight)
                }
        
        # Sort by combined score
        results = sorted(combined.values(), key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def rerank_results(self, query: str, results: List[Dict], top_k: int = 3) -> List[Dict]:
        """Re-rank results using Cohere"""
        if not results:
            return []
        
        documents = [r['text'] for r in results]
        
        rerank_response = self.cohere_client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=documents,
            top_n=min(top_k, len(documents))
        )
        
        # Map back to original results with metadata
        reranked = []
        for item in rerank_response.results:
            original_result = results[item.index]
            reranked.append({
                'text': original_result['text'],
                'metadata': original_result['metadata'],
                'relevance_score': item.relevance_score
            })
        
        return reranked
    
    def query(self, question: str, top_k: int = 3) -> Dict:
        """
        Main query function combining all components:
        1. Hybrid search
        2. Re-ranking
        3. GPT-4 answer generation
        """
        if not self.collection:
            return {
                'answer': "Please upload documents first!",
                'sources': []
            }
        
        # Step 1: Hybrid search
        search_results = self.hybrid_search(question, top_k=10)
        
        # Step 2: Re-rank
        reranked_results = self.rerank_results(question, search_results, top_k=top_k)
        
        # Step 3: Generate answer with GPT-4
        context = "\n\n".join([
            f"Source: {r['metadata']['source']}\n{r['text']}"
            for r in reranked_results
        ])
        
        prompt = f"""Answer the question based on the context below. 
If the answer cannot be found in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""
        
        response = self.openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        
        answer = response.choices[0].message.content
        
        return {
            'answer': answer,
            'sources': reranked_results
        }