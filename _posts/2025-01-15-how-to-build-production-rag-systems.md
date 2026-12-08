---
layout: post
title: "How to Build Production RAG Systems: Lessons from Processing 10K+ Documents"
description: "A comprehensive guide to building scalable Retrieval Augmented Generation systems based on real-world experience at CleverFlow, covering vector databases, embeddings, chunking strategies, and deployment."
date: 2025-01-15
categories: [AI, RAG, Production ML]
tags: [LangChain, Qdrant, FastAPI, Vector Databases, RAG Systems, Production ML, Document Intelligence]
author: "Huzefa Nalkheda Wala"
---

At CleverFlow I built a RAG (Retrieval Augmented Generation) system that handles over 10,000 documents a day, including multimodal analysis. It runs for several enterprise clients at 99.5% uptime, and queries come back in under a second.

What follows is the architecture we actually run, the things that went wrong along the way, and the changes that moved the numbers. Most of it applies to any RAG system you'd put in front of real users.

## What RAG is, and when it earns its place

RAG pairs a large language model with a retrieval step over your own documents. Rather than answering from training data alone, the system does three things on each query: it retrieves relevant documents from a knowledge base, adds that text to the prompt, and then generates an answer grounded in your data.

That buys you a few things. Answers hallucinate less because they're tied to real documents. You can update the knowledge base without retraining anything. And the model stays close to your domain instead of giving generic responses.

## The architecture

Here's the shape of what we run at CleverFlow.

```mermaid
flowchart TD
    A["Documents (10K+)"] --> B["Chunking & Processing"]
    B --> C["Embedding Model"]
    C --> D[("Vector DB (Qdrant)")]
    Q["User Query"] --> QP["Query Processing"]
    D --> SS["Semantic Search"]
    SS --> QP
    QP --> RR["Re-ranking"]
    RR --> LLM["LLM (GPT / LLaMA)"]
    CACHE[("Redis Cache")] --> LLM
    LLM --> API["FastAPI Response"]
```

## Step 1: picking a vector database

Most of what the system does well or badly traces back to the vector database, so it's worth getting right early. We went with Qdrant. Its HNSW index returns searches in under 100ms across millions of vectors, the metadata filtering is good enough to cut the search space before you ever rank vectors, and you can scale out by sharding collections. Monitoring and health checks come built in, which matters once it's in production.

The ones we looked at and didn't pick: Faiss is fast and fine if you're on a single machine. Pinecone is a managed service and gets you to a proof of concept quickly. Weaviate has the strongest multi-modal story of the three.

Here's the Qdrant setup we settled on:
```python
# Example: Qdrant setup with optimal settings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(url="http://localhost:6333")

# Create collection with HNSW index
client.create_collection(
    collection_name="documents",
    vectors_config=VectorParams(
        size=768,  # BGE embedding dimension
        distance=Distance.COSINE,
        on_disk=False  # Keep in memory for speed
    ),
    hnsw_config={
        "m": 16,  # Number of edges per node
        "ef_construct": 100  # Quality vs speed tradeoff
    }
)
```

## Step 2: choosing an embedding model

We tried several embedding models and ended up on BGE (BAAI General Embedding), specifically `BAAI/bge-large-en-v1.5`. The full model is 1024 dimensions, though we run the 768 variant for speed. It gave the best retrieval quality on our documents, and a batch of 10 queries embeds in about 50ms.

The others were close. E5-large has better multilingual support if you need it. OpenAI's text-embedding-3 is good, but the cost adds up at our volume. Sentence-Transformers is the one to reach for if you plan to fine-tune on your own data.

One thing worth doing: load the model once at startup and embed in batches rather than one text at a time.
```python
from sentence_transformers import SentenceTransformer

# Load model once at startup
model = SentenceTransformer('BAAI/bge-large-en-v1.5')

# Batch processing for efficiency
def embed_documents(texts: list[str]) -> list[list[float]]:
    return model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True  # For cosine similarity
    ).tolist()
```

## Step 3: chunking

If a RAG system gives bad answers, chunking is usually the first place I look. Bad chunks mean bad retrieval, and no amount of re-ranking downstream fixes that.

We chunk semantically with sliding windows:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,        # Tokens, not characters
    chunk_overlap=50,      # Maintain context
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len
)

chunks = splitter.split_text(document_text)
```

A few rules we stick to. Keep chunks between 512 and 1024 tokens so they fit the embedding model's context. Overlap them by 10-20% so a thought that straddles a boundary isn't cut in half. Split on paragraphs first and sentences second, not on a fixed character count. And carry metadata on every chunk: source document, page number, section.

One step past the basics got us about 30% better retrieval: prepend a little document context to each chunk before embedding it.

```python
def create_enriched_chunks(document):
    """Add context to chunks for better retrieval"""
    chunks = []

    for i, chunk in enumerate(base_chunks):
        # Prepend document context
        enriched = f"""
        Document: {document.title}
        Section: {document.sections[i]}

        {chunk}
        """

        chunks.append({
            'text': enriched,
            'metadata': {
                'doc_id': document.id,
                'page': document.pages[i],
                'chunk_index': i,
                'total_chunks': len(base_chunks)
            }
        })

    return chunks
```

## Step 4: hybrid search

Pure vector search misses exact matches, which is a problem when someone searches for a product code or a specific name. So we run both vector and keyword search and fuse the results:

```python
def hybrid_search(query: str, top_k: int = 10):
    # 1. Vector search (semantic)
    query_vector = embed_model.encode(query)
    vector_results = qdrant_client.search(
        collection_name="documents",
        query_vector=query_vector,
        limit=top_k
    )

    # 2. Keyword search (BM25)
    keyword_results = bm25_index.search(query, top_k)

    # 3. Fusion (RRF - Reciprocal Rank Fusion)
    combined = reciprocal_rank_fusion(
        [vector_results, keyword_results],
        weights=[0.7, 0.3]  # Favor semantic
    )

    return combined[:top_k]
```

This gave us 20-30% better retrieval accuracy than vector search on its own.

## Step 5: re-ranking

The documents that come back aren't always in the right order; the best match is often third or fourth. A cross-encoder re-ranks them by scoring each candidate against the query directly:

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank_results(query: str, results: list):
    # Score each result with cross-encoder
    pairs = [[query, doc.content] for doc in results]
    scores = reranker.predict(pairs)

    # Sort by scores
    reranked = sorted(
        zip(results, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, score in reranked]
```

## Step 6: caching (40% lower cost)

Adding a Redis cache was the single change that helped us most. Repeated queries are common, and there's no reason to pay for the same answer twice:

```python
import redis
import hashlib
import json

redis_client = redis.Redis(host='localhost', port=6379)

def cached_rag_query(query: str):
    # Create cache key
    cache_key = f"rag:{hashlib.md5(query.encode()).hexdigest()}"

    # Check cache
    cached = redis_client.get(cache_key)
    if cached:
        return json.loads(cached)

    # Process query
    result = rag_pipeline(query)

    # Cache for 1 hour
    redis_client.setex(
        cache_key,
        3600,
        json.dumps(result)
    )

    return result
```

On cached queries, responses came back 60% faster, and inference costs dropped 40%.

## Step 7: the FastAPI service

The API in front of all this handles input validation, timeouts, and errors so the pipeline doesn't take down the service:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging

app = FastAPI(title="RAG API")
logger = logging.getLogger(__name__)

class Query(BaseModel):
    text: str
    top_k: int = 5
    use_cache: bool = True

@app.post("/query")
async def query_documents(query: Query):
    try:
        # Input validation
        if len(query.text) < 10:
            raise HTTPException(400, "Query too short")

        # Process with timeout
        result = await asyncio.wait_for(
            rag_pipeline(query.text, query.top_k),
            timeout=30.0
        )

        return {
            "answer": result.answer,
            "sources": result.sources,
            "confidence": result.confidence
        }

    except asyncio.TimeoutError:
        logger.error(f"Timeout for query: {query.text}")
        raise HTTPException(504, "Query timeout")

    except Exception as e:
        logger.exception("RAG error")
        raise HTTPException(500, str(e))

@app.get("/health")
async def health_check():
    """Health check for monitoring"""
    return {
        "status": "healthy",
        "vector_db": check_qdrant(),
        "llm": check_llm()
    }
```

## Step 8: Docker

We containerize the service and download the embedding model at build time so the first request isn't slow:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Download models at build time
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5')"

# Run
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

And the Docker Compose file that wires together Qdrant, Redis, and the API:

```yaml
version: '3.8'
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - ./qdrant_data:/qdrant/storage

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  rag-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - QDRANT_URL=http://qdrant:6333
      - REDIS_URL=redis://redis:6379
    depends_on:
      - qdrant
      - redis
```

## What we measure in production

You can't tune what you don't track. We export query counts, latency, and cache hits to Prometheus:

```python
from prometheus_client import Counter, Histogram

# Metrics
query_counter = Counter('rag_queries_total', 'Total queries')
query_duration = Histogram('rag_query_duration_seconds', 'Query latency')
cache_hits = Counter('rag_cache_hits_total', 'Cache hits')

@query_duration.time()
def process_query(query: str):
    query_counter.inc()

    # Check cache
    if cached_result := get_from_cache(query):
        cache_hits.inc()
        return cached_result

    # Process
    return rag_pipeline(query)
```

Where those numbers sit today: 99.5% uptime, 850ms at P95, a 42% cache hit rate, 50,000+ queries a day, and 10,000+ documents indexed.

## What actually moved the numbers

Batching documents in groups of 100 indexed about 3x faster than one at a time. Running the LLM calls concurrently with `asyncio` roughly doubled throughput. 4-bit quantization cut memory use by 75% and we barely saw the accuracy drop. Pooling database connections instead of opening a new one per request took 40% off latency. And trimming the prompts to the point, which cut tokens by about 30%, lowered the bill without hurting answers.

## Mistakes we made (so you don't have to)

The ones that cost us the most time: chunks over 1000 tokens, where the LLM loses the thread; skipping metadata filtering, so the system retrieves documents it never needed to look at; relying on vector search alone and missing exact keyword hits; no cache, which means paying for the same query again and again; synchronous processing that falls over under load; thin error handling that crashes on edge cases; and no monitoring, which leaves you guessing about what to fix.

## What it costs

Our monthly bill for 50K queries:

- **Qdrant Cloud**: $150 (2GB RAM, 10M vectors)
- **OpenAI API**: $200 (with caching: was $500)
- **Redis**: $20 (managed instance)
- **Compute**: $100 (2x CPU instances)

That comes to roughly $470 a month to run RAG in production.

## Where to go next

Once the basics are solid, there's plenty left to try. Multi-modal RAG brings in images, tables, and charts. Agentic RAG lets the model decide which tools to call. You can fine-tune embeddings on your own domain, rewrite or expand queries before retrieval, and feed user ratings back in so retrieval improves over time.

## A few last things

None of this came together on the first try. Getting the system to production quality took about three months, and most of that was tuning rather than building. If I had to compress what we learned: the vector database choice shows up everywhere, so Qdrant earned its spot; chunking semantically beats fixed-size splitting by a wide margin; hybrid search catches what vector search alone misses; the cache paid for itself in the first week; and you can't tune what you aren't measuring. The rest is iteration, driven by what users actually ask.

The stack behind all of this: LangChain for orchestration, Qdrant for the vector store, FastAPI for the API, Redis for caching, Docker for packaging, PyTorch for model inference, and Sentence Transformers for embeddings.

## Get in touch

Working on RAG, or stuck on something? Reach out:

- **GitHub**: [github.com/huzaifa525](https://github.com/huzaifa525)
- **LinkedIn**: [linkedin.com/in/huzefanalkheda](https://linkedin.com/in/huzefanalkheda)
- **HuggingFace**: [huggingface.co/huzaifa525](https://huggingface.co/huzaifa525)

---

*If you've built RAG systems of your own, I'm curious what tripped you up. Drop a comment or send me a note.*
