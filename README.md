# Embeddings and Vector Search

A hands-on learning repository covering **Embeddings, Vector Representations, Similarity Search, Approximate Nearest Neighbors (ANN), Vector Databases, Hybrid Search, and Retrieval-Augmented Generation (RAG).**

The goal of this repository is to understand how machines represent information as vectors and how modern AI applications use those vectors to retrieve relevant information.

Whether you're learning Semantic Search, building RAG applications, or exploring LLM Engineering, these concepts form an important foundation.

---

## Table of Contents

1. [Introduction](#introduction)
2. [What You'll Learn](#what-youll-learn)
3. [Repository Structure](#repository-structure)
4. [Topics Covered](#topics-covered)
   - [Embeddings](#1-embeddings)
   - [K-Nearest Neighbors](#2-k-nearest-neighbors-knn)
   - [Approximate Nearest Neighbors](#3-approximate-nearest-neighbors-ann)
   - [Objects and Vectors in Vector Databases](#4-objects-and-vectors-in-vector-databases)
   - [Sparse, Dense and Hybrid Search](#5-sparse-dense-and-hybrid-search)
   - [Multilingual Search and RAG](#6-multilingual-search-and-retrieval-augmented-generation)
5. [Technologies Used](#technologies-used)
6. [Getting Started](#getting-started)
7. [Real-World Applications](#real-world-applications)
8. [Learning Roadmap](#learning-roadmap)

---

## Introduction

Traditional databases retrieve information using exact values, keywords, and predefined conditions.

But what happens when we want to search based on meaning rather than exact words?

For example:

- Search query: `How can I improve my sleep?`
- Relevant document: `Tips for getting better rest at night.`

A traditional keyword search might not identify these as related because they use different words.

This is where **Embeddings and Vector Search** become useful.

Embeddings convert information such as text, images, and other data into numerical representations called vectors. These vectors capture meaningful patterns and relationships in the original information.

Vector Search uses these representations to find information that is conceptually similar to a given query.

These techniques are widely used in modern AI applications, particularly Semantic Search and Retrieval-Augmented Generation (RAG).

---

## What You'll Learn

By working through this repository, you will understand:

- How embeddings are generated from text and images.
- How information is represented in high-dimensional vector spaces.
- How to measure similarity and distance between vectors.
- How K-Nearest Neighbors identifies similar vectors.
- Why Approximate Nearest Neighbors is important for large datasets.
- How vector databases store and retrieve information.
- How Weaviate works as a vector database.
- Differences between sparse and dense retrieval.
- How Hybrid Search combines multiple retrieval techniques.
- How multilingual search can retrieve relevant information across languages.
- How vector search contributes to Retrieval-Augmented Generation.

---

## Repository Structure

```text
embeddings-and-vector-search/
│
├── 001_embeddings.ipynb
│
├── 002_knn.ipynb
│
├── 003_approximate_nearest_neighbours.ipynb
│
├── 004_objects_vectors.ipynb
│
├── 005_hybridsearch.ipynb
│
├── 006_multilingual_RAG_search.ipynb
│
└── README.md
```

---

## Topics Covered

### 1. Embeddings

**Notebook:** `001_embeddings.ipynb`

Embeddings are numerical representations of information.

An embedding model takes an input, such as a sentence or an image, and converts it into a vector containing numerical values.

For example:

```text
Input:
"The weather is beautiful today."

Embedding:
[0.21, -0.45, 0.67, 0.12, ...]
```

These numbers represent learned features and relationships within the input.

This notebook explores:

- What embeddings are and where they come from.
- Representing images and NLP sentences as vectors.
- Understanding vector dimensions.
- Visualizing embeddings.
- Understanding relationships between vectors.
- Measuring distances between embeddings.

**Distance and similarity metrics:**

- Euclidean Distance (L2)
- Manhattan Distance (L1)
- Dot Product
- Cosine Similarity / Cosine Distance

**Why does this matter?**

Embeddings are the foundation of semantic search. They allow AI applications to retrieve information based on meaning rather than relying exclusively on matching keywords.

### 2. K-Nearest Neighbors (KNN)

**Notebook:** `002_knn.ipynb`

K-Nearest Neighbors is an algorithm used to identify the closest data points to a given query.

Imagine you have thousands of documents, each represented by an embedding.

When a user submits a search query:

1. Convert the query into an embedding.
2. Calculate its distance from the stored vectors.
3. Identify the closest vectors.
4. Return the corresponding documents.

This notebook explores:

- Understanding KNN.
- Finding nearest vectors.
- Using distance metrics.
- Implementing nearest-neighbor search with NumPy and Scikit-learn.
- Understanding the computational cost of nearest-neighbor search.

**Why does this matter?**

KNN introduces the fundamental idea behind vector retrieval: finding the most similar data points in a vector space.

### 3. Approximate Nearest Neighbors (ANN)

**Notebook:** `003_approximate_nearest_neighbours.ipynb`

As datasets grow, comparing a query against every stored vector becomes computationally expensive.

For example, imagine searching through 10 million document embeddings.

An exact nearest-neighbor search may require comparing the query against all 10 million vectors.

Approximate Nearest Neighbors (ANN) solves this scalability problem by using indexing techniques to find highly relevant neighbors without exhaustively checking every vector.

This notebook explores:

- The limitations of exact nearest-neighbor search.
- Approximate Nearest Neighbor search.
- Understanding graph-based indexing.
- Hierarchical Navigable Small World (HNSW).
- Building an HNSW graph.
- Understanding how Weaviate uses vector indexing.

**Why does this matter?**

ANN is an important technique behind scalable vector search systems. It helps improve retrieval speed when working with large embedding collections.

### 4. Objects and Vectors in Vector Databases

**Notebook:** `004_objects_vectors.ipynb`

A vector database stores vector representations along with their associated data and metadata.

For example, a document stored in a vector database might contain:

```json
{
  "question": "What is machine learning?",
  "answer": "Machine learning is a subset of AI.",
  "category": "Technology",
  "vector": [0.21, -0.45, 0.67, 0.12]
}
```

This allows us to retrieve the original information using its vector representation.

This notebook explores:

- Setting up a Weaviate vector database.
- Understanding collections and objects.
- Creating database schemas.
- Generating and storing embeddings.
- Retrieving stored vectors.
- Performing similarity searches.
- Applying distance thresholds.
- CRUD operations:
  - Create
  - Read
  - Update
  - Delete

**Why does this matter?**

Vector databases are essential components of many modern AI applications. They provide a way to store and retrieve information using semantic similarity.

### 5. Sparse, Dense and Hybrid Search

**Notebook:** `005_hybridsearch.ipynb`

There are different ways to retrieve relevant information from a dataset.

**Dense Search**

Dense search uses embeddings to understand the semantic meaning of a query.

Example:

```text
Query: How can I improve my sleep?

Relevant document:
Tips for getting better rest at night.
```

Even though the words are different, the meanings are related.

**Sparse Search**

Sparse search focuses on keyword matching and term importance.

One popular algorithm used for this purpose is BM25.

Example:

```text
Query: Python programming

Relevant document:
Python programming tutorials for beginners.
```

**Hybrid Search**

Hybrid Search combines dense and sparse retrieval techniques.

It uses both semantic similarity and keyword relevance to retrieve useful results.

This notebook explores:

- Dense vector search.
- Sparse retrieval using BM25.
- Hybrid Search.
- Combining semantic and keyword-based retrieval.
- Searching using Weaviate.

**Why does this matter?**

Dense search is useful for understanding meaning, while sparse search is useful for exact terms and keywords.

Combining both can improve retrieval quality, especially when queries contain specific names, technical terms, or concepts.

### 6. Multilingual Search and Retrieval-Augmented Generation

**Notebook:** `006_multilingual_RAG_search.ipynb`

AI applications should be able to retrieve relevant information even when users communicate in different languages.

Multilingual embeddings help represent text from different languages in a shared semantic space, allowing cross-language retrieval when supported by the embedding model.

For example:

```text
English:
What is artificial intelligence?

Spanish:
¿Qué es la inteligencia artificial?
```

A multilingual embedding model can represent these queries in a way that allows semantically related content to be retrieved across languages.

This notebook also introduces Retrieval-Augmented Generation (RAG).

**What is RAG?**

Retrieval-Augmented Generation combines information retrieval with Large Language Models.

Instead of relying only on the knowledge learned during model training, an LLM can retrieve relevant information from an external knowledge source and use it to generate an answer.

A simplified RAG workflow:

```text
User Query
    |
    v
Generate Query Embedding
    |
    v
Search Vector Database
    |
    v
Retrieve Relevant Documents
    |
    v
Provide Context to LLM
    |
    v
Generate Response
    |
    v
Final Answer
```

This notebook explores:

- Multilingual retrieval.
- Searching with different languages.
- Retrieval-Augmented Generation.
- Using retrieved information as context for an LLM.
- Understanding how retrieval supports LLM applications.

**Why does this matter?**

RAG is one of the important architectural patterns used to build AI assistants, document question-answering systems, enterprise knowledge assistants, and domain-specific chatbots.

---

## Technologies Used

The notebooks use the following technologies and libraries:

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations and vector manipulation |
| Matplotlib | Data visualization |
| TensorFlow / Keras | Neural network-based image embeddings |
| Scikit-learn | Nearest-neighbor search |
| Sentence Transformers | Text embeddings |
| NetworkX | Graph-based ANN exploration |
| Weaviate | Vector database |
| OpenAI API | Embedding and LLM integration |
| Jupyter Notebook | Interactive learning environment |

---

## Getting Started

### Prerequisites

Before running the notebooks, make sure you have:

- Python 3.9 or later (depending on library compatibility).
- Jupyter Notebook or JupyterLab.
- Basic Python knowledge.
- Familiarity with NumPy is helpful.

### 1. Clone the repository

```bash
git clone https://github.com/bhanu-nattalla/embeddings-and-vector-search.git
```

### 2. Navigate to the project

```bash
cd embeddings-and-vector-search
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Jupyter

```bash
pip install notebook jupyterlab
```

Install the required libraries used by the notebooks:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy tensorflow sentence-transformers networkx python-dotenv weaviate-client openai
```

**Note:** The notebooks use different library versions and some use the legacy Weaviate Python client API. You may need compatible package versions or minor code updates to run them successfully. The installation command is a starting point, not a verified, pinned environment for every notebook.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in numerical order and execute their cells.

**Important:** Some notebooks use external services, API credentials, or embedded Weaviate instances. Configure the required credentials and services before executing those sections.

---

## Real-World Applications

The concepts covered in this repository are useful for building:

| Application | How embeddings and vector search help |
|---|---|
| Semantic Search | Retrieve documents based on meaning |
| RAG Applications | Retrieve relevant context for LLMs |
| AI Chatbots | Answer questions using external knowledge |
| Recommendation Systems | Find similar products, users, or content |
| Image Search | Retrieve visually similar images |
| Enterprise Search | Search across company documents |
| Multilingual AI | Retrieve information across languages |
| Knowledge Assistants | Search and answer questions from knowledge bases |

---
