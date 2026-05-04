# 📰 Fake News Detection Using Deep Learning

## Title
**Fake News Detection Using Deep Learning — FNN vs GRU vs LSTM with GloVe Embeddings**

---

## Student Details

| Field       | Details           |
|-------------|-------------------|
| **Name**    | Kanchan Thakur    |
| **Roll No** | 24                |

---

## Problem Statement

Misinformation and fake news have become a serious threat to public discourse, democracy, and trust in media. Manually identifying fake news at scale is impractical. This project addresses the problem of **binary text classification** — automatically determining whether a given news article is **Fake (0)** or **Real (1)** — using three different deep learning architectures trained on a large labeled news dataset.

---

## Explanation

### Objective
Build, train, and compare three deep learning models to classify news articles as fake or real, using pre-trained GloVe word embeddings as a shared foundation.

### Dataset
**Fake and Real News Dataset** — Kaggle  
🔗 [https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

- **Total samples:** 44,898 articles  
- **Fake news:** 23,481  
- **Real news:** 21,417  
- **Split:** 70% Train | 15% Validation | 15% Test

### Word Embeddings
All three models use **GloVe 6B 100-dimensional pre-trained embeddings** (~400,000 vocabulary). This gives the models pre-learned word meaning from the start, dramatically improving convergence speed and accuracy.

- Words covered by GloVe: **94.8%** (18,950 / 20,000 vocabulary tokens)

---

### Techniques & Models

#### Model 1 — Feedforward Neural Network (FNN)
```
GloVe Embedding (frozen) → GlobalAveragePooling1D
→ Dense(128, ReLU) → Dropout(0.4)
→ Dense(64, ReLU)  → Dropout(0.3)
→ Dense(1, Sigmoid)
```
- Acts as a **bag-of-words baseline** — no sequential context
- Embedding layer is frozen (GloVe weights not updated)
- **Test Accuracy: 96.61%**

#### Model 2 — GRU (Gated Recurrent Unit)
```
GloVe Embedding (fine-tuned) → Bidirectional GRU(64)
→ Dropout(0.4) → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
```
- Captures **sequential word context** using gated memory cells
- Bidirectional: reads text both forward and backward
- Embedding layer is fine-tuned during training
- **Test Accuracy: 99.82%**

#### Model 3 — LSTM (Long Short-Term Memory)
```
GloVe Embedding (fine-tuned) → Bidirectional LSTM(64)
→ Dropout(0.4) → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
```
- Captures **long-range dependencies** in text using memory cells with forget/input/output gates
- Bidirectional: reads text in both directions for richer context
- Embedding layer is fine-tuned during training
- **Test Accuracy: 99.90%** 🏆

---

### Results Summary

| Model  | Architecture                          | Test Accuracy |
|--------|---------------------------------------|:-------------:|
| FNN    | GloVe (frozen) + GlobalAvgPool + Dense | 96.61%        |
| GRU    | GloVe (fine-tuned) + BiGRU(64) + Dense | 99.82%        |
| **LSTM** | **GloVe (fine-tuned) + BiLSTM(64) + Dense** | **99.90%** 🏆 |

### Key Findings
- **Sequential models (GRU, LSTM) vastly outperform the FNN**, demonstrating that word order and context matter significantly in fake news detection.
- **GloVe embeddings** are critical — without pre-trained embeddings, LSTM would need far more epochs to simultaneously learn word meaning and sequence patterns.
- **Bidirectional architecture** allows models to capture linguistic context from both directions, boosting accuracy.
- The best model, **LSTM**, achieves near-perfect 99.90% test accuracy with a macro F1-score of 1.00.

### Future Work
- Transformer-based approaches: BERT / DistilBERT
- Ensemble of FNN + LSTM predictions for robustness
- Extended sequence length (MAX_LEN = 500+) for longer articles

---

## Project Structure

```
📁 Fake_News_Detection/
├── Fake_News_Detection_Final.ipynb   # Main project notebook
├── README.md                          # This file
└── video_explanation.mp4              # 8–10 min video walkthrough
```

---

## Requirements

- Python 3.x
- TensorFlow 2.x
- NumPy, Pandas, Matplotlib, Seaborn
- scikit-learn
- GloVe 6B 100d embeddings ([nlp.stanford.edu/data/glove.6B.zip](http://nlp.stanford.edu/data/glove.6B.zip))

---

## Dataset Link

🔗 [Fake and Real News Dataset on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
