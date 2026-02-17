# Physics RAG System 🚀

## Overview

This project implements a modular **Retrieval-Augmented Generation (RAG)** system using:

- SentenceTransformers for semantic embeddings  
- FAISS for efficient vector similarity search  
- FLAN-T5 for grounded answer generation  

The system retrieves relevant context from a knowledge base and generates answers strictly based on the retrieved information.

---

## Problem Statement

Large Language Models (LLMs) rely on pre-trained knowledge and may hallucinate answers.

This project reduces hallucination by:

- Storing knowledge externally  
- Retrieving relevant documents using semantic search  
- Forcing the model to generate answers strictly from retrieved context  

---

## Architecture

User Query  
↓  
Embedding Model (SentenceTransformers)  
↓  
Vector Search (FAISS – Cosine Similarity)  
↓  
Top-K Relevant Documents  
↓  
Instruction-Tuned LLM (FLAN-T5)  
↓  
Final Grounded Answer  

---

## Project Structure

Physics-RAG-System/  
│  
├── data/  
│   └── documents.txt  
│  
├── src/  
│   ├── embeddings.py  
│   ├── retrieval.py  
│   ├── generation.py  
│   └── main.py  
│  
├── requirements.txt  
├── README.md  
└── .gitignore  

---

## Technologies Used

- Python  
- PyTorch  
- SentenceTransformers  
- FAISS  
- HuggingFace Transformers  
- Google Colab (GPU)

---

## Key Features

- Cosine similarity-based semantic retrieval  
- Deterministic generation (no random sampling)  
- Modular architecture  
- GPU support (if available)  
- Clean separation of embedding, retrieval, and generation  

---

## How to Run

```bash
pip install -r requirements.txt
cd src
python main.py
```

