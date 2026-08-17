# Semantic Product Search & Recommendation Engine

An embedding-powered product search engine using **Sentence Transformers** (`all-MiniLM-L6-v2`) and **FAISS** for vector similarity.

The system supports:

* Natural-language semantic product search
* Similar product recommendations
* Business-aware re-ranking using rating and stock availability
* REST APIs using FastAPI
* Fully local and reproducible embeddings
* Automated testing with `pytest`

---

## Table of Contents

* [Overview](#overview)
* [Features](#features)
* [Setup](#setup)
* [Data Source](#data-source)
* [Architecture](#architecture)
* [How It Works](#how-it-works)
* [API Endpoints](#api-endpoints)
* [Search Relevance Evidence](#search-relevance-evidence)
* [Recommendation Examples](#recommendation-examples)
* [Re-ranking Formula](#re-ranking-formula)
* [Testing](#testing)
* [Project Structure](#project-structure)
* [Tech Stack](#tech-stack)

---

## Overview

This project implements a semantic product search and recommendation engine.

Instead of relying on exact keyword matching, product information is converted into vector embeddings using the `all-MiniLM-L6-v2` sentence-transformer model. These embeddings are stored in a **FAISS** vector index, allowing natural-language queries to retrieve products based on semantic meaning.

For example, a user can search:

```text
cozy winter jacket
```

even when the product title does not contain the exact phrase "cozy winter jacket".

The system understands the semantic relationship between concepts such as:

* cozy → warm / insulated
* winter → thermal / cold-weather
* jacket → outerwear / coat / parka

Search results are then re-ranked using business signals such as product rating and stock availability.

---

## Features

### Semantic Search

Search products using natural language rather than exact keywords.

Example:

```text
cozy winter jacket
```

can retrieve:

* Insulated Parkas
* Puffer Coats
* Flannel-Lined Jackets
* Quilted Vests

### Similar Product Recommendations

Given a product ID, the system finds semantically similar products using the product's embedding.

Example:

```text
Noise-Cancelling Over-Ear Headphones
```

can recommend:

* Wireless Earbuds
* Bluetooth Speakers
* Other audio electronics

### Business-Aware Re-ranking

Search results are re-ranked using:

* Semantic similarity
* Product rating
* Stock availability

The semantic similarity remains the dominant signal.

### REST API

The application is built using **FastAPI** and provides interactive Swagger documentation.

### Fully Local

The embedding model runs locally and does not require an external API key.

---

# Setup

## Prerequisites

* Python 3.10+
* pip

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mayurrishii/Trailblazers_semantic_search.git
cd Trailblazers_semantic_search
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Build the FAISS index

This generates product embeddings and creates the FAISS vector index from the catalog.

```bash
python build_index.py
```

### 4. Start the API server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

The API will be available at:

```text
http://localhost:8000
```

Interactive Swagger UI:

```text
http://localhost:8000/docs
```

---

## TensorFlow / Keras Compatibility

On systems with TensorFlow/Keras 3 installed, you may need to enable legacy Keras before running the application.

### Linux / macOS

```bash
export TF_USE_LEGACY_KERAS=1
```

### Windows PowerShell

```powershell
$env:TF_USE_LEGACY_KERAS='1'
```

Then run the index builder or API server normally.

---

# Data Source

The project uses a **synthetic product catalog** containing 60 hand-written products across 5 categories.

| Category          | Products |
| ----------------- | -------: |
| Outerwear         |       12 |
| Electronics       |       12 |
| Home & Kitchen    |       12 |
| Sports & Outdoors |       12 |
| Books & Education |       12 |
| **Total**         |   **60** |

## Categories

### Outerwear

12 products including:

* Parkas
* Vests
* Windbreakers
* Fleece
* Coats

### Electronics

12 products including:

* Laptops
* Headphones
* Speakers
* Monitors
* Smartwatches

### Home & Kitchen

12 products including:

* Cookware
* Coffee makers
* Air purifiers
* Robot vacuums

### Sports & Outdoors

12 products including:

* Yoga mats
* Dumbbells
* Tents
* Bicycles
* Paddleboards

### Books & Education

12 products including:

* Mathematics
* Cooking
* Science fiction
* Machine learning
* Languages
* Finance

---

## Why Synthetic Data?

The catalog was deliberately designed to demonstrate the difference between **semantic search** and traditional keyword matching.

Product titles intentionally avoid relying on obvious search keywords.

For example, a user might search:

```text
cozy winter jacket
```

without the catalog containing an exact product named "Cozy Winter Jacket".

The semantic model instead identifies related concepts and retrieves products such as:

* Insulated parkas
* Puffer coats
* Flannel-lined jackets
* Quilted vests

This makes the catalog useful for demonstrating semantic retrieval.

Several products are also marked as **out of stock** (`stock = 0`) to demonstrate business-aware re-ranking.

### Source File

```text
data/raw_catalog.json
```

---

# Architecture

```text
┌──────────────┐
│  Raw Catalog │
│    (JSON)    │
└──────┬───────┘
       │
       ▼
┌─────────────────┐
│   catalog.py    │
│ Clean / Normalize│
└────────┬────────┘
         │
         ▼
┌──────────────────┐
│  Combined Text   │
│ Per Product      │
│                  │
│ Title            │
│ Description      │
│ Category         │
│ Attributes       │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│  embeddings.py  │
│                 │
│ all-MiniLM-     │
│ L6-v2            │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    index.py     │
│                 │
│ FAISS           │
│ IndexFlatIP     │
└────────┬────────┘
         │
         ├─────────────────────┐
         │                     │
         ▼                     ▼
┌─────────────────┐   ┌─────────────────┐
│   search.py     │   │ recommend.py    │
│                 │   │                 │
│ Semantic Search │   │ Similar Products│
└────────┬────────┘   └────────┬────────┘
         │                     │
         └──────────┬──────────┘
                    ▼
          ┌─────────────────┐
          │   reranker.py   │
          │                 │
          │ Similarity      │
          │ Rating          │
          │ Stock           │
          └────────┬────────┘
                   │
                   ▼
          ┌─────────────────┐
          │     main.py     │
          │                 │
          │    FastAPI      │
          │      /docs      │
          └─────────────────┘
```

---

# How It Works

## 1. Product Data Preparation

Each product contains information such as:

* Title
* Description
* Category
* Attributes
* Rating
* Stock

The product information is cleaned and normalized by `catalog.py`.

---

## 2. Combined Product Text

Instead of embedding only the product title, multiple fields are combined into a single text representation.

Conceptually:

```text
Title + Description + Category + Attributes
```

This gives the embedding model more context.

Embedding only the title could lose important information contained in the description and attributes.

---

## 3. Generate Embeddings

The project uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The model generates **384-dimensional embeddings**.

These embeddings represent the semantic meaning of each product.

---

## 4. Build the FAISS Index

The generated embeddings are stored in a FAISS:

```text
IndexFlatIP
```

index.

The vectors are normalized before indexing:

```text
normalize_embeddings=True
```

Because the vectors are normalized, inner product becomes equivalent to cosine similarity.

Therefore:

```text
Cosine Similarity ≈ Inner Product
```

This is a simple and appropriate approach for a catalog of only 60 products.

---

## 5. Semantic Query Search

When a user searches for a query:

```text
cozy winter jacket
```

the query is converted into an embedding using the same model.

FAISS then compares the query embedding against all product embeddings and returns the most semantically similar products.

---

## 6. Business-Aware Re-ranking

The retrieved products are subsequently re-ranked using:

```text
Similarity
Rating
Stock availability
```

Semantic similarity remains the most important signal.

---

# API Endpoints

## 1. Search Products

```http
GET /search?q=<query>&top_n=<int>
```

Embeds the query using the same sentence-transformer model and retrieves the most semantically similar products.

Results are then re-ranked using business signals.

### Example

```http
GET /search?q=cozy%20winter%20jacket&top_n=5
```

---

## 2. Similar Products

```http
GET /products/{product_id}/similar?top_n=<int>
```

Returns products similar to the specified product.

The source product itself is excluded from the results.

### Example

```http
GET /products/ELEC-002/similar?top_n=5
```

---

## 3. List All Products

```http
GET /products
```

Returns the complete product catalog.

---

## 4. Index Status

```http
GET /index/status
```

Returns the health/status information for the FAISS index.

---

# Search Relevance Evidence

The following tests demonstrate that the system performs semantic retrieval rather than simple keyword matching.

---

## Test 1 — Non-Keyword-Matching Query

### Query

```text
cozy winter jacket
```

None of the product titles need to contain the exact phrase "cozy winter jacket".

The semantic model bridges the conceptual gap.

| Rank | Product                                | Similarity | Final Score |
| ---: | -------------------------------------- | ---------: | ----------: |
|    1 | Heavyweight Flannel-Lined Denim Jacket |      0.593 |       0.699 |
|    2 | Men's Quilted Down Vest                |      0.489 |       0.622 |
|    3 | Children's Insulated Parka             |      0.465 |       0.614 |
|    4 | Waxed Canvas Field Jacket              |      0.445 |       0.607 |
|    5 | Thermal Puffer Coat with Hood          |      0.442 |       0.585 |

**Result:** All five results are Outerwear products.

This demonstrates that the model understands that:

```text
cozy + winter + jacket
```

is associated with warm, insulated outerwear.

---

## Test 2 — Paraphrase Query

### Query

```text
portable music speaker
```

| Rank | Product                            | Category    | Similarity |
| ---: | ---------------------------------- | ----------- | ---------: |
|    1 | Compact Portable Bluetooth Speaker | Electronics |       0.59 |
|    2 | Smart Home Voice Assistant Speaker | Electronics |       0.39 |
|    3 | True Wireless Sport Earbuds        | Electronics |       0.32 |

**Result:** The system correctly identifies the portable Bluetooth speaker despite the different wording.

---

## Test 3 — Vague / Broad Query

### Query

```text
something for exercising
```

| Rank | Product                          | Category          |
| ---: | -------------------------------- | ----------------- |
|    1 | Yoga Mat with Alignment Lines    | Sports & Outdoors |
|    2 | Resistance Band Set with Handles | Sports & Outdoors |
|    3 | Adjustable Dumbbell Set 5-50 lbs | Sports & Outdoors |
|    4 | Foam Roller for Muscle Recovery  | Sports & Outdoors |
|    5 | Compression Leg Sleeves          | Sports & Outdoors |

**Result:** The system returns a relevant collection of fitness and exercise products.

---

## Test 4 — No-Good-Match Query

### Query

```text
quantum mechanical flux capacitor for time travel
```

The catalog does not contain a meaningful match for this query.

The system does not crash.

Instead, it returns the closest available products with appropriately low similarity scores.

Example:

| Rank | Product                   | Similarity |
| ---: | ------------------------- | ---------: |
|    1 | Closest available product |     < 0.30 |

This demonstrates graceful handling of out-of-domain queries.

---

## Test 5 — Semantic Gap

### Query

```text
something to keep beverages hot
```

| Rank | Product                                     | Relevance |
| ---: | ------------------------------------------- | --------- |
|    1 | Insulated Stainless Steel Water Bottle 32oz | High      |
|    2 | Programmable Drip Coffee Maker              | Medium    |
|    3 | Pour-Over Coffee Dripper with Carafe        | Medium    |

**Result:** The system identifies products related to keeping or preparing hot beverages even when the exact query terms are not present in the product title.

---

# Recommendation Examples

## Headphones → Audio Electronics

### Source Product

```text
Noise-Cancelling Over-Ear Headphones
Product ID: ELEC-002
```

### Similar Products

| Rank | Product                            | Similarity |
| ---: | ---------------------------------- | ---------: |
|    1 | True Wireless Sport Earbuds        |      0.611 |
|    2 | Compact Portable Bluetooth Speaker |      0.404 |
|    3 | Smart Home Voice Assistant Speaker |      0.366 |
|    4 | Fitness Tracking Smartwatch        |      0.354 |
|    5 | Wireless Ergonomic Mouse           |      0.352 |

The recommendations remain primarily within electronics, with audio and wireless products appearing near the top.

---

## Parka → Outerwear

### Source Product

```text
Children's Insulated Parka
Product ID: OUTW-001
```

Similar products are predominantly other outerwear products, including:

* Thermal puffer coats
* Snow bib overalls
* Fleece pullovers
* Other cold-weather clothing

The recommendation system does not return unrelated products such as laptops as top recommendations.

---

# Re-ranking Formula

The final ranking score is calculated using:

```text
final_score =
    (similarity × 0.70)
    + (normalized_rating × 0.20)
    + (stock_bonus × 0.10)
```

## Signal Weights

| Weight | Signal            | Rationale                                               |
| -----: | ----------------- | ------------------------------------------------------- |
|   0.70 | Cosine similarity | Primary signal because this is a semantic search engine |
|   0.20 | Normalized rating | Rewards well-reviewed products                          |
|   0.10 | Stock bonus       | Gives a small ranking boost to available products       |

### Rating Normalization

Product ratings are normalized to the range `0-1`:

```text
normalized_rating = rating / 5.0
```

### Stock Bonus

```text
stock_bonus = 1.0  if stock > 0
stock_bonus = 0.0  if stock = 0
```

Out-of-stock products are **not removed**.

Instead, they receive no stock bonus and can therefore rank below an equally relevant in-stock product.

---

# Re-ranking in Action

## Query

```text
portable cooking device
```

| Rank | Product                              | Stock | Similarity | Final Score |
| ---: | ------------------------------------ | ----: | ---------: | ----------: |
|    1 | Electric Ceramic Cooktop - Portable  | **0** |      0.608 |       0.586 |
|    2 | 8-Piece Stainless Steel Cookware Set |    20 |      0.297 |       0.492 |

The electric cooktop has significantly higher semantic similarity:

```text
0.608 vs 0.297
```

However, it is out of stock and therefore does not receive the stock bonus.

If the cooktop were in stock, its final score would be:

```text
0.686
```

instead of:

```text
0.586
```

This demonstrates how business signals influence ranking without overpowering semantic relevance.

---

# Testing

Run the complete test suite using:

```bash
pytest tests/ -v -p no:langsmith
```

## Test Coverage

The project contains **26 tests** covering search, recommendations, and re-ranking.

| Test Module         | Tests | Coverage                                                                                                                           |
| ------------------- | ----: | ---------------------------------------------------------------------------------------------------------------------------------- |
| `test_search.py`    |     8 | Semantic queries, paraphrases, vague queries, no-match queries, `top_n`, fields, sorting, beverage queries                         |
| `test_recommend.py` |     7 | Outerwear, electronics, books, self-exclusion, invalid IDs, cross-category checks, score fields                                    |
| `test_reranker.py`  |    11 | Formula correctness, stock penalty, zero similarity, zero rating, normalization, demotion, sorting, ties, dominance, empty results |

### Total

```text
26 tests
26 passing
```

---

# Project Structure

```text
SemanticTask/
│
├── main.py
│   └── FastAPI application, route registration, lifespan startup
│
├── catalog.py
│   └── Loading, cleaning, and normalizing product data
│
├── embeddings.py
│   └── Embedding generation using all-MiniLM-L6-v2
│
├── index.py
│   └── FAISS index creation, saving, loading, and searching
│
├── search.py
│   └── Query embedding, retrieval, and semantic search
│
├── recommend.py
│   └── Similar-product recommendations
│
├── reranker.py
│   └── Similarity + rating + stock re-ranking
│
├── schemas.py
│   └── Pydantic request/response models
│
├── build_index.py
│   └── Script for building/rebuilding the FAISS index
│
├── data/
│   ├── raw_catalog.json
│   │   └── Source product catalog
│   │
│   ├── product_index.faiss
│   │   └── Generated FAISS vector index
│   │
│   └── product_ids.json
│       └── Product ID mapping for the FAISS index
│
├── tests/
│   ├── conftest.py
│   │   └── pytest path configuration
│   │
│   ├── test_search.py
│   │   └── Semantic search tests
│   │
│   ├── test_recommend.py
│   │   └── Recommendation tests
│   │
│   └── test_reranker.py
│       └── Re-ranking tests
│
├── screenshots/
│   └── Swagger UI screenshots
│
├── requirements.txt
│   └── Python dependencies
│
├── .gitignore
│   └── Ignored generated/cache files
│
└── README.md
    └── Project documentation
```

---

# Tech Stack

| Technology                | Purpose                         |
| ------------------------- | ------------------------------- |
| **Python 3.10+**          | Core programming language       |
| **Sentence Transformers** | Semantic embedding generation   |
| **all-MiniLM-L6-v2**      | 384-dimensional embedding model |
| **FAISS**                 | Vector similarity search        |
| **FastAPI**               | REST API framework              |
| **Pydantic**              | Data validation and API schemas |
| **Pytest**                | Automated testing               |

---

# Key Design Decisions

## 1. Combined Text Embeddings

The system embeds:

```text
Title + Description + Category + Attributes
```

rather than only the product title.

This provides richer semantic context and improves retrieval quality.

---

## 2. Normalized Embeddings + IndexFlatIP

Embeddings are normalized before being inserted into FAISS.

The system uses:

```text
FAISS IndexFlatIP
```

With normalized vectors:

```text
Inner Product = Cosine Similarity
```

This provides a simple and accurate similarity implementation for a small catalog.

---

## 3. Semantic Similarity as the Primary Signal

The ranking weights deliberately prioritize semantic relevance:

```text
70% → Semantic similarity
20% → Rating
10% → Stock
```

This prevents business signals from dominating the actual relevance of a search result.

---

## 4. Out-of-Stock Products Are Not Hidden

Out-of-stock products remain searchable.

Instead of completely removing them, the ranking system applies a small penalty by withholding the stock bonus.

This allows the system to distinguish between:

```text
Highly relevant but unavailable
```

and:

```text
Slightly less relevant but available
```

---

# End-to-End Flow

The complete request flow is:

```text
User Query
    │
    ▼
FastAPI /search
    │
    ▼
Query Text
    │
    ▼
all-MiniLM-L6-v2
    │
    ▼
384-Dimensional Query Embedding
    │
    ▼
Normalize Embedding
    │
    ▼
FAISS IndexFlatIP
    │
    ▼
Semantic Similarity Results
    │
    ▼
Re-ranking
    │
    ├── 70% Semantic Similarity
    ├── 20% Product Rating
    └── 10% Stock Availability
    │
    ▼
Sorted Results
    │
    ▼
FastAPI JSON Response
```

For recommendations:

```text
Product ID
    │
    ▼
Find Product Embedding
    │
    ▼
FAISS Similarity Search
    │
    ▼
Exclude Source Product
    │
    ▼
Re-rank Results
    │
    ▼
Return Similar Products
```

---

# Example Commands

### Build the index

```bash
python build_index.py
```

### Start the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Run tests

```bash
pytest tests/ -v -p no:langsmith
```

### Open Swagger UI

```text
http://localhost:8000/docs
```

---

# Conclusion

This project demonstrates a complete semantic product search pipeline:

```text
Product Catalog
      ↓
Text Processing
      ↓
Sentence Transformer Embeddings
      ↓
FAISS Vector Index
      ↓
Semantic Retrieval
      ↓
Business-Aware Re-ranking
      ↓
FastAPI
      ↓
Search & Recommendations
```

The system demonstrates that embedding-based retrieval can understand **meaning and intent**, rather than depending entirely on exact keyword matches.

It also shows how semantic relevance can be combined with real-world business signals such as **rating** and **stock availability** to produce more practical search results.
