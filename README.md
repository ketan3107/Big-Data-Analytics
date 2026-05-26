# 📰 BBC News Text Classification — Big Data Analytics

> **Big Data Analytics Course Project (M508B)**
> GISMA University of Applied Sciences | Student: Ketan Sharma (GH1044613)

---

## 📌 Project Overview

This project applies **NLP and text classification** techniques to automatically categorise BBC news articles into one of five topics: **Business, Entertainment, Politics, Sport, or Tech**.

The core business problem: news organisations need to route each new article to the correct section of their website without manual editor intervention. This project builds and compares three text vectorisation strategies, each paired with a **Linear SVM** classifier, to find the most accurate automated solution.

---

## 🗂️ Repository Contents

| File | Description |
|------|-------------|
| Big_Data_Final1.ipynb | Full analysis notebook — EDA, preprocessing, 3 models, comparison |
| bbc-text.csv | Raw BBC News dataset (2,225 articles, 2004–2005) |

---

## 📋 Dataset Overview

- **Source:** BBC News Archive (2004–2005)
- **Records:** 2,225 articles
- **Columns:** category, text
- **Target classes:** 5 categories

| Category | Count |
|----------|-------|
| Sport | 511 |
| Business | 510 |
| Politics | 417 |
| Tech | 401 |
| Entertainment | 386 |

Class imbalance ratio (max/min): **1.32** — nearly balanced, no oversampling needed.

---

## 🔄 Workflow

### 1. Data Loading & Understanding
- Loaded BBC dataset (2225 x 2), renamed and retyped columns
- Encoded target labels numerically (target column: 0–4)
- Checked for nulls (none found) and class distribution

### 2. Exploratory Data Analysis
- Article length analysis: char_len and word_len per article and per category
- Word clouds: overall and per category to visualise common vocabulary
- Class distribution bar chart and pie chart

### 3. Text Preprocessing (for modelling)
- Removed emails, URLs, digits, and punctuation using regex
- Lowercased all text
- Removed stopwords (NLTK)
- Applied lemmatization for word normalisation
- Stratified 80/20 train-test split (StratifiedKFold for CV)

### 4. Three Text Vectorisation Models

**Model 1 — One-Hot (Binary Bag-of-Words) + LinearSVC**
- CountVectorizer (binary=True, max_features=3000, unigrams only)
- 5-fold Stratified CV on training set

**Model 2 — TF-IDF + LinearSVC**
- TfidfVectorizer (max_features=5000, ngram_range=(1,2) — unigrams + bigrams)
- Captures word importance weighting and phrase-level patterns

**Model 3 — Word2Vec Embeddings + LinearSVC**
- Trained Gensim Word2Vec (Skip-gram, vector_size=100, window=5, min_count=5, 10 epochs)
- Each document represented as average of its word vectors
- Captures semantic similarity between words

---

## 🤖 Results

| Model | CV F1 (macro) | Test Accuracy | Test F1 (macro) |
|-------|--------------|---------------|-----------------|
| One-Hot + LinearSVC | 0.9664 | 97.98% | 0.9796 |
| **TF-IDF + LinearSVC** | **0.9723** | **98.65%** | **0.9858** |
| Word2Vec + LinearSVC | 0.9717 | 97.08% | 0.9699 |

TF-IDF with unigrams and bigrams is the best model — highest accuracy (98.65%) and F1 score (0.9858). Including bigrams captures phrases like "prime minister" and "stock market" that are strong category signals.

Word2Vec scores well on cross-validation but generalises slightly worse than TF-IDF on the test set, suggesting TF-IDF's explicit term weighting is better suited to this task.

---

## 💡 Key Findings

- **TF-IDF outperforms** raw one-hot encoding by adding term importance weighting — common words across all articles are downweighted, letting category-specific vocabulary dominate.
- **Bigrams boost performance**: phrases like "stock market", "prime minister", "world cup" are far more discriminative than individual words alone.
- **Word2Vec generalises well** but needs more training data to outperform TF-IDF on small corpora like this one.
- **Sport and Business** are the most separable categories; Entertainment articles are most commonly confused with other categories due to overlapping vocabulary.
- **LinearSVM** is highly effective for text classification — fast, interpretable, and robust even in high-dimensional sparse feature spaces.

---

## 🛠️ Tech Stack

- Python, Pandas, NumPy — Data loading and manipulation
- Matplotlib, Seaborn — Visualisation (distributions, word clouds, class balance)
- NLTK — Stopword removal, text preprocessing
- Scikit-learn — CountVectorizer, TfidfVectorizer, LinearSVC, StratifiedKFold, metrics
- Gensim (Word2Vec) — Word embedding training
- WordCloud — Visual word frequency exploration
- Jupyter Notebook — Interactive development environment

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/ketan3107/Big-Data-Analytics.git
cd Big-Data-Analytics

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn gensim nltk wordcloud jupyter

# 3. Download NLTK stopwords
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"

# 4. Open the notebook
jupyter notebook Big_Data_Final1.ipynb
```

The dataset (bbc-text.csv) is included in the repo — no separate download needed.

---

## 👤 Author

**Ketan Sharma** | Roll No: GH1044613
MSc Data Science, AI & Digital Business — GISMA University of Applied Sciences
[LinkedIn](https://www.linkedin.com/in/ketan-sharma-993a0a1b6) | [GitHub](https://github.com/ketan3107)
