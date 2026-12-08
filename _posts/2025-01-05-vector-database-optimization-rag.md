---
layout: post
title: "Vector Database Optimization: Reducing RAG Query Latency by 60%"
description: "Practical techniques for optimizing vector database performance in production RAG systems, covering indexing strategies, caching, and monitoring that reduced our query latency from 2.1s to 850ms."
date: 2025-01-05
categories: [RAG, Vector Databases, Optimization]
tags: [Qdrant, Faiss, Vector Databases, Performance, RAG Systems, Production ML, Optimization]
author: "Huzefa Nalkheda Wala"
---

When we shipped our RAG system at CleverFlow, average query latency was **2.1 seconds**. Users told us it felt slow, and they were right. Over a few weeks of work we got it down to **850ms**, a **60% reduction**.

This post walks through what we changed, with the code and the numbers we measured along the way.

## Where the time went

Here is what the first version looked like:

```mermaid
flowchart TD
    A["User Query · 50ms"] --> B["Embedding Generation · 200ms"]
    B --> C["Vector Search · 1500ms<br/>BOTTLENECK"]:::bottleneck
    C --> D["LLM Generation · 350ms"]
    D --> E(["Total: 2.1 s"])
    classDef bottleneck fill:#fde8e8,stroke:#b42318,color:#7a271a
```

Vector search alone accounted for 71% of the total, so that is where we started.

## Why vector search was slow

Profiling turned up four problems:

1. **No indexing** - brute force search across 2M vectors
2. **No caching** - repeated queries went straight to the database
3. **Large embeddings** - 1536 dimensions, from OpenAI
4. **No connection pooling** - a new connection for every query

We worked through them one at a time.

## Optimization 1: HNSW indexing (40% faster)

Our first Qdrant setup used **flat indexing**, which is brute force:

```python
# Slow: Brute force search
client.create_collection(
    collection_name="documents",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
    # No index specified = brute force
)
```

**Search time**: 1500ms across 2M vectors

HNSW (Hierarchical Navigable Small World) builds a multi-layer graph that gives you logarithmic search time instead.

```python
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, HnswConfigDiff

client = QdrantClient(url="http://localhost:6333")

client.create_collection(
    collection_name="documents_optimized",
    vectors_config=VectorParams(
        size=768,  # Reduced from 1536 (explained below)
        distance=Distance.COSINE,
        on_disk=False  # Keep in RAM for speed
    ),
    hnsw_config=HnswConfigDiff(
        m=16,              # Edges per node (balance speed/accuracy)
        ef_construct=100,  # Construction time quality
        full_scan_threshold=10000  # Use HNSW above this size
    )
)
```

### The parameters that matter

**`m` (number of edges)**:
- Higher means more accuracy and more memory
- The useful range is 16-32
- We settled on 16

**`ef_construct`** (build quality):
- Higher means a better index but a slower build
- We left it at 100, which is also the default

**`ef` (search quality)**:
```python
# Search with custom ef
results = client.search(
    collection_name="documents_optimized",
    query_vector=query_embedding,
    limit=10,
    search_params={"hnsw_ef": 128}  # Higher = more accurate
)
```

We tested a few configurations against each other:

| Configuration | Search Time | Accuracy |
|--------------|-------------|----------|
| Flat indexing | 1500ms | 100% |
| HNSW (m=8, ef=64) | 420ms | 94% |
| **HNSW (m=16, ef=128)** | **900ms** | **98%** |
| HNSW (m=32, ef=256) | 1200ms | 99.5% |

We went with m=16, ef=128: **900ms, 40% faster, and 98% accuracy**. The jump to m=32 cost us 300ms for about a point and a half of recall, which was not worth it.

## Optimization 2: smaller embeddings (30% faster)

We had been using OpenAI's `text-embedding-3-large`, which returns 1536-dimension vectors:

```python
# Expensive embeddings
embeddings = openai.Embedding.create(
    model="text-embedding-3-large",
    input=texts
)  # Returns 1536-dim vectors
```

Those vectors cost us on every axis: more compute per similarity calculation, more memory to hold them, and slower search as a result.

We switched to BGE-large, which gives 768-dimension vectors:

```python
from sentence_transformers import SentenceTransformer

# Smaller, faster, free
model = SentenceTransformer('BAAI/bge-large-en-v1.5')
embeddings = model.encode(texts)  # Returns 768-dim vectors
```

Here is how the models compared on our data:

| Model | Dimensions | Search Time | Quality | Cost/1M |
|-------|-----------|-------------|---------|---------|
| OpenAI 3-large | 1536 | 900ms | Excellent | $130 |
| OpenAI 3-small | 1536 | 900ms | Very Good | $20 |
| **BGE-large** | **768** | **630ms** | **Very Good** | **$0** |
| BGE-base | 768 | 630ms | Good | $0 |

BGE-large came out ahead: 30% faster, 98% of the quality, and nothing per million since it runs locally.

### How we migrated

```python
def migrate_to_bge():
    """Migrate from OpenAI embeddings to BGE"""
    # Load new embedding model
    bge_model = SentenceTransformer('BAAI/bge-large-en-v1.5')

    # Create new collection
    client.create_collection(
        collection_name="documents_bge",
        vectors_config=VectorParams(size=768, distance=Distance.COSINE)
    )

    # Re-embed and upload
    batch_size = 100
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        texts = [doc['content'] for doc in batch]

        # Generate new embeddings
        embeddings = bge_model.encode(texts, show_progress_bar=True)

        # Upload to new collection
        client.upsert(
            collection_name="documents_bge",
            points=[
                {
                    "id": doc['id'],
                    "vector": embedding.tolist(),
                    "payload": doc['metadata']
                }
                for doc, embedding in zip(batch, embeddings)
            ]
        )

    print("Migration complete!")
```

## Optimization 3: Redis caching (50% hit rate)

A lot of users ask the same handful of questions:
- "What is RAG?"
- "How to fine-tune LLaMA?"
- "Best practices for vector databases?"

We were hitting the database **every time**, even when two queries were identical. Caching on the embedding fixed that.

```python
import redis
import hashlib
import numpy as np
from typing import Optional

redis_client = redis.Redis(host='localhost', port=6379, decode_responses=False)

def semantic_cache_key(query_vector: np.ndarray) -> str:
    """Create cache key from embedding"""
    # Round to reduce cache misses from tiny differences
    rounded = np.round(query_vector, decimals=4)
    vector_hash = hashlib.md5(rounded.tobytes()).hexdigest()
    return f"rag:vector:{vector_hash}"

def get_cached_results(query_vector: np.ndarray) -> Optional[list]:
    """Check cache for similar query"""
    cache_key = semantic_cache_key(query_vector)
    cached = redis_client.get(cache_key)

    if cached:
        return json.loads(cached)
    return None

def cache_results(query_vector: np.ndarray, results: list, ttl: int = 3600):
    """Cache search results for 1 hour"""
    cache_key = semantic_cache_key(query_vector)
    redis_client.setex(
        cache_key,
        ttl,
        json.dumps(results)
    )

# Usage
def search_with_cache(query: str, top_k: int = 10):
    # Generate embedding
    query_vector = bge_model.encode(query)

    # Check cache
    cached = get_cached_results(query_vector)
    if cached:
        logger.info("Cache hit!")
        return cached

    # Cache miss - search database
    results = client.search(
        collection_name="documents_bge",
        query_vector=query_vector.tolist(),
        limit=top_k
    )

    # Cache results
    cache_results(query_vector, results)

    return results
```

### What the cache did

After a week of production traffic:

```
Total queries: 50,234
Cache hits: 24,891 (49.5%)
Cache misses: 25,343 (50.5%)

Average latency:
- Cache hit: 12ms
- Cache miss: 630ms

Effective latency: (0.495 × 12ms) + (0.505 × 630ms) = 324ms
```

A roughly 50% hit rate cut effective latency by about 51% on the cached path.

### Going further with approximate matching

Exact-key caching only catches identical embeddings. To catch near-duplicate queries too, you can match on cosine similarity:

```python
from scipy.spatial.distance import cosine

def find_similar_cached(query_vector: np.ndarray, threshold: float = 0.95):
    """Find similar cached queries"""
    # Scan recent cache keys (store vectors in Redis)
    recent_keys = redis_client.keys("rag:vector:*")[:1000]

    for key in recent_keys:
        cached_vector = np.frombuffer(redis_client.get(f"{key}:vec"))
        similarity = 1 - cosine(query_vector, cached_vector)

        if similarity >= threshold:
            return redis_client.get(key)

    return None
```

## Optimization 4: connection pooling

We were opening a fresh Qdrant connection on every query:

```python
def search(query):
    client = QdrantClient(url="http://qdrant:6333")  # ❌ New connection
    results = client.search(...)
    return results
```

That cost 50-100ms per connection. Keeping one client around and reusing it removes the overhead:

```python
from qdrant_client import QdrantClient
from functools import lru_cache

@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Singleton Qdrant client"""
    return QdrantClient(
        url="http://qdrant:6333",
        timeout=30,
        prefer_grpc=True  # Faster than HTTP
    )

# Usage
client = get_qdrant_client()  # Reused across requests
results = client.search(...)
```

That saved about 50ms per query.

## Optimization 5: parallel queries

When we needed to run several searches at once, we were doing them in sequence:

```python
def search_multiple(queries: list[str]):
    results = []
    for query in queries:
        result = search(query)  # ❌ Sequential
        results.append(result)
    return results

# Takes: len(queries) × 630ms
```

Running them concurrently with the async client collapses that to the time of the slowest one:

```python
import asyncio
from qdrant_client import AsyncQdrantClient

async_client = AsyncQdrantClient(url="http://qdrant:6333")

async def search_async(query: str):
    query_vector = bge_model.encode(query)
    return await async_client.search(
        collection_name="documents_bge",
        query_vector=query_vector.tolist(),
        limit=10
    )

async def search_multiple_parallel(queries: list[str]):
    tasks = [search_async(q) for q in queries]
    results = await asyncio.gather(*tasks)
    return results

# Usage
results = asyncio.run(search_multiple_parallel(queries))

# Takes: max(query times) ≈ 630ms regardless of count!
```

That turned 5 queries from 3150ms into 630ms.

## Optimization 6: metadata filtering

Often you only need recent or in-category documents, but the search still scanned all 2M vectors:

```python
# Slow: Search everything
results = client.search(
    collection_name="documents_bge",
    query_vector=query_vector,
    limit=10
)
```

Filtering by metadata before the vector search shrinks the space it has to cover:

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Fast: Filter before vector search
results = client.search(
    collection_name="documents_bge",
    query_vector=query_vector,
    query_filter=Filter(
        must=[
            FieldCondition(
                key="year",
                match=MatchValue(value=2024)
            ),
            FieldCondition(
                key="category",
                match=MatchValue(value="medical")
            )
        ]
    ),
    limit=10
)
```

This took the search space from 2M down to 150K vectors and latency from 630ms to 280ms. Accuracy held, since the filter only drops documents that were never relevant.

## Optimization 7: batch indexing

Inserting documents one at a time was painfully slow:

```python
for doc in documents:
    client.upsert(
        collection_name="documents_bge",
        points=[{
            "id": doc['id'],
            "vector": embed(doc['text']),
            "payload": doc['metadata']
        }]
    )
# Takes: 20 minutes for 10K docs
```

Embedding and upserting in batches cut that down a lot:

```python
from tqdm import tqdm

def batch_index(documents: list, batch_size: int = 100):
    """Efficient batch indexing"""
    for i in tqdm(range(0, len(documents), batch_size)):
        batch = documents[i:i+batch_size]

        # Batch embed
        texts = [doc['text'] for doc in batch]
        embeddings = bge_model.encode(texts, batch_size=32)

        # Batch upsert
        points = [
            {
                "id": doc['id'],
                "vector": embedding.tolist(),
                "payload": doc['metadata']
            }
            for doc, embedding in zip(batch, embeddings)
        ]

        client.upsert(
            collection_name="documents_bge",
            points=points,
            wait=False  # Don't wait for confirmation
        )

# Takes: 3 minutes for 10K docs (6.7x faster!)
```

## Optimization 8: monitoring and profiling

### What we track

```python
from prometheus_client import Histogram, Counter
import time

# Metrics
search_latency = Histogram(
    'vector_search_latency_seconds',
    'Vector search latency',
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)
cache_hits = Counter('cache_hits_total', 'Cache hits')
cache_misses = Counter('cache_misses_total', 'Cache misses')

def monitored_search(query: str):
    start = time.time()

    # Check cache
    if cached := get_cached_results(query):
        cache_hits.inc()
        search_latency.observe(time.time() - start)
        return cached

    cache_misses.inc()

    # Search
    results = search(query)

    search_latency.observe(time.time() - start)
    return results
```

### Grafana dashboard

The metrics we keep on the dashboard:

1. **P50, P95, P99 latency** - tail latency is what users feel
2. **Cache hit rate** - tells us whether the cache is earning its keep
3. **Query volume** - for capacity planning
4. **Error rate** - to catch problems early
5. **Vector DB memory** - to know when to scale

## The final architecture

After all of this, the flow looks like this:

```mermaid
flowchart TD
    A["User Query · 50ms"] --> B["Embedding Generation · 80ms<br/>BGE faster than OpenAI"]
    B --> C{"Redis Cache Check · 12ms"}
    C -->|"hit · 50%"| H(["Cache Hit: 442ms<br/>79% faster"])
    C -->|"miss · 50%"| D["Metadata Filtering · 20ms<br/>reduce search space"]
    D --> E["HNSW Vector Search · 280ms<br/>optimized index + smaller dims"]
    E --> F["LLM Generation · 350ms"]
    F --> M(["Cache Miss: 850ms<br/>60% faster"])
    H --> R(["Effective avg: 646ms · 69% faster"])
    M --> R
```

## Performance summary

| Optimization | Latency Reduction | Cost Impact |
|-------------|-------------------|-------------|
| HNSW Indexing | -600ms (40%) | +10% memory |
| BGE Embeddings | -270ms (30%) | $0 (was $130/M) |
| Redis Caching | -318ms (51% × 630ms) | +$20/month |
| Connection Pooling | -50ms | $0 |
| Metadata Filtering | -350ms | $0 |
| **Total** | **-1250ms (60%)** | **Saves $110/month** |

## The complete system

```python
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import redis
import hashlib
import json
from functools import lru_cache

# Initialize once
@lru_cache(maxsize=1)
def get_clients():
    qdrant = QdrantClient(url="http://qdrant:6333", prefer_grpc=True)
    redis_client = redis.Redis(host='localhost', port=6379)
    model = SentenceTransformer('BAAI/bge-large-en-v1.5')
    return qdrant, redis_client, model

def optimized_search(
    query: str,
    top_k: int = 10,
    filters: dict = None,
    use_cache: bool = True
):
    """Production-optimized vector search"""
    qdrant, redis_client, model = get_clients()

    # 1. Generate embedding (80ms)
    query_vector = model.encode(query)

    # 2. Check cache (12ms)
    if use_cache:
        cache_key = f"rag:{hashlib.md5(query.encode()).hexdigest()}"
        if cached := redis_client.get(cache_key):
            return json.loads(cached)

    # 3. Build filters
    query_filter = None
    if filters:
        query_filter = Filter(must=[
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filters.items()
        ])

    # 4. Vector search with HNSW (280ms)
    results = qdrant.search(
        collection_name="documents_bge",
        query_vector=query_vector.tolist(),
        query_filter=query_filter,
        limit=top_k,
        search_params={"hnsw_ef": 128}
    )

    # 5. Cache results
    if use_cache:
        redis_client.setex(cache_key, 3600, json.dumps(results))

    return results
```

## What we learned

The HNSW index was the single biggest win at 40% faster, and the cache was close behind once the hit rate settled around 50%. Dropping to BGE's 768 dimensions helped on both speed and cost, and none of this would have been possible to reason about without monitoring in place first.

A few things we tried and dropped. Quantizing to 8-bit vectors saved memory but cost us too much accuracy. Pushing the cache TTL past an hour started serving stale results. And bumping m up to 64 doubled memory for barely any gain in recall.

If I were doing it again, the order would be the same: profile first so you are not guessing, fix the actual bottleneck, watch the tail latency rather than the average, and keep the dashboards up so you are not flying blind.

The stack, for reference: Qdrant for the vector store, Redis for caching, BGE-large for embeddings, and Prometheus and Grafana for metrics. All of it is running in production at CleverFlow, serving 50K+ queries daily at 99.5% uptime.

## Resources

- **Qdrant Docs**: [qdrant.tech/documentation](https://qdrant.tech/documentation/)
- **BGE Model**: [HuggingFace](https://huggingface.co/BAAI/bge-large-en-v1.5)
- **Redis**: [redis.io](https://redis.io/)

## Connect

Optimizing RAG systems? Let's chat:

- **GitHub**: [github.com/huzaifa525](https://github.com/huzaifa525)
- **LinkedIn**: [linkedin.com/in/huzefanalkheda](https://linkedin.com/in/huzefanalkheda)

---

*What's your biggest RAG performance challenge? Share in the comments!*
