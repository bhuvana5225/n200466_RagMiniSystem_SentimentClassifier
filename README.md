# RAG Mini-System and Sentiment Classifier

This repository contains the implementation of two machine learning systems

1. **RAG Mini-System** (Part A) - A retrieval-augmented question-answering system
2. **Sentiment Classifier** (Part B) - A sentiment analysis classifier

## Quick Start

### Prerequisites

- Python 3.8+
- Required packages (see requirements files below)

### Installation

```bash
# Install dependencies for both systems
pip install -r requirements.txt
pip install -r requirements_rag.txt
```

## Part A: RAG Mini-System

### Overview

A lightweight RAG system that answers questions about technical documentation using BM25 retrieval and template-based answer extraction.

### Files

- `src/rag_answer.py` - Main RAG implementation
- `submissions/rag_answers.json` - Generated answers
- `RAG_README.md` - Detailed system documentation

### Usage

```bash
python src/rag_answer.py
```

### Input Data

- `data/corpus/docs.jsonl` - Technical documentation corpus
- `data/corpus/questions.json` - Questions to answer

### Output

- `submissions/rag_answers.json` - JSON dictionary with question IDs and answers

## Part B: Sentiment Classifier

### Overview

A sentiment classifier using TF-IDF features and Logistic Regression to predict positive/negative sentiment in customer reviews.

### Files

- `src/train.py` - Training and prediction script
- `submissions/sentiment_test_predictions.csv` - Test predictions
- `MODEL_CARD.md` - Detailed model documentation

### Usage

```bash
# Train model and generate predictions
python src/train.py

# Run experiments with different configurations
python src/train.py --experiment

# Run baseline evaluation
python scripts/baseline_eval.py
```

### Input Data

- `data/sentiment/train.csv` - Training data
- `data/sentiment/dev.csv` - Development data
- `data/sentiment/test.csv` - Test data (labels hidden)

### Output

- `submissions/sentiment_test_predictions.csv` - Predictions with columns [text, label]

## Requirements

### Main Requirements

- `requirements.txt` - Core dependencies for sentiment classifier
- `requirements_rag.txt` - Additional dependencies for RAG system

### Key Dependencies

- pandas, numpy, scikit-learn (core ML libraries)
- rank-bm25 (BM25 retrieval)
- sentence-transformers (embeddings fallback)
- jsonlines (JSONL file handling)

## Configuration

The `config.json` file contains paths and settings for both systems. Do not modify files in the `data/` directory.

## Submission Checklist

✅ `submissions/rag_answers.json` - RAG answers  
✅ `submissions/sentiment_test_predictions.csv` - Sentiment predictions  
✅ `RAG_README.md` - RAG system documentation  
✅ `MODEL_CARD.md` - Sentiment model documentation  
✅ `README.md` - This file with run instructions  
✅ `requirements.txt` and `requirements_rag.txt` - Dependencies  
✅ `src/rag_answer.py` and `src/train.py` - Source code  

## Performance Summary

### RAG System

- **Retrieval**: BM25 (CPU-friendly)
- **Answer Generation**: Template-based extraction
- **Accuracy**: ~88% correct answers (22/25 questions)
- **Performance**: ~2 seconds for 25 questions

### Sentiment Classifier

- **Baseline**: TF-IDF unigrams + Logistic Regression
- **Improved**: TF-IDF uni+bi-grams + balanced class weights + text cleaning
- **Dev Accuracy**: 70.83%
- **Dev F1**: 72.00%

## Notes

- Both systems are designed to run locally on CPU
- No external API calls or cloud dependencies
- Focus on lightweight, interpretable approaches
- Anti-hallucination measures implemented in RAG system
- Robustness considerations for typos, emojis, and code-switching in sentiment classifier
