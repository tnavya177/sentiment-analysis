# 💬 Sentiment Analysis using NLP

A machine learning web application built with **Streamlit** that classifies customer reviews as **Positive**, **Negative**, or **Neutral** using an end-to-end NLP pipeline.

---
INPUT APP INTERFACE
<img width="1218" height="778" alt="sentiment photo" src="https://github.com/user-attachments/assets/2078a7e8-c71e-4d3d-9727-9877060c0937" />
output
![Uploading Screenshot 2026-03-04 144947.png…]()




## 📌 Project Overview

This project uses a dataset of 10,000 customer reviews to train and compare multiple classifiers — Naive Bayes, Logistic Regression, and SVM — achieving **93% classification accuracy**. Text is preprocessed using NLTK and features are extracted using TF-IDF and CountVectorizer.

---

## 🚀 Features

- ✅ Classifies reviews as **Positive**, **Negative**, or **Neutral**
- ✅ Choose between **3 classifiers**: Naive Bayes, Logistic Regression, SVM
- ✅ Choose between **2 vectorizers**: TF-IDF and CountVectorizer
- ✅ Shows **probability bar chart** for predictions
- ✅ Displays **preprocessed text** after tokenization & stemming
- ✅ Provides **actionable insights** based on sentiment

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| Python 3 | Core programming language |
| Streamlit | Interactive web application |
| NLTK | Tokenization, stopword removal, stemming |
| Scikit-learn | ML classifiers & feature extraction |
| TF-IDF & CountVectorizer | Feature extraction from text |
| Pandas & NumPy | Data manipulation |
| Pickle | Model serialization |

---

## 📁 Project Structure

```
sentiment-analysis/
│
├── app.py                  # Streamlit web application
├── train_model.py          # Model training script
├── generate_dataset.py     # Dataset generation script
├── sentiment_dataset.csv   # Dataset (10,000 reviews)
├── sentiment_model.pkl     # Trained Logistic Regression model
├── nb_model.pkl            # Trained Naive Bayes model
├── svm_model.pkl           # Trained SVM model
├── tfidf_vectorizer.pkl    # Fitted TF-IDF Vectorizer
├── count_vectorizer.pkl    # Fitted Count Vectorizer
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🧠 NLP Pipeline

1. **Text Preprocessing**
   - Lowercasing
   - Removing special characters
   - Tokenization (NLTK)
   - Stopword Removal (NLTK)
   - Stemming (Porter Stemmer)

2. **Feature Extraction**
   - TF-IDF Vectorizer (max 5000 features)
   - CountVectorizer (max 5000 features)

3. **Classifiers Trained & Compared**
   - Naive Bayes (MultinomialNB)
   - Logistic Regression
   - Support Vector Machine (LinearSVC)

4. **Evaluation Metrics**
   - Accuracy, Precision, Recall, F1-Score
   - Confusion Matrix

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate dataset & train model
```bash
python generate_dataset.py
python train_model.py
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

### 5. Open in browser
```
http://localhost:8501
```

---

## 📈 Project Workflow

1. **Data Generation** - 10,000 synthetic customer reviews (Positive/Negative/Neutral)
2. **Text Preprocessing** - Tokenization, stopword removal, stemming using NLTK
3. **Feature Extraction** - TF-IDF and CountVectorizer
4. **Model Training** - Naive Bayes, Logistic Regression, SVM
5. **Model Evaluation** - Accuracy, Precision, Recall, F1-Score, Confusion Matrix
6. **Deployment** - Streamlit web app

---

## 🙋‍♀️ Author

**Pragathi Margani**
- GitHub: [@marganipragathi8-debug](https://github.com/marganipragathi8-debug)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
