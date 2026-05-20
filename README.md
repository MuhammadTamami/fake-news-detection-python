# Fake News Detection System

An NLP-based Fake News Detection System using Machine Learning and TF-IDF Vectorization. This project classifies news articles as Real News or Fake News using Passive Aggressive Classifier.

---

## Features

- Text preprocessing using NLP
- TF-IDF Vectorization
- Multiple Machine Learning models comparison
- REST API using Flask
- Fake News Prediction

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Flask
- Matplotlib

---

## Machine Learning Models

- Logistic Regression
- Naive Bayes
- Passive Aggressive Classifier

---

## Best Model Result

### Passive Aggressive Classifier

| Metric | Score |
|---|---|
| Accuracy | 99.24% |
| Precision | 99.13% |
| Recall | 99.27% |
| F1 Score | 99.20% |

---

## Project Structure

```bash
fake-news-detection-system/
│
├── dataset/
├── notebooks/
├── best_model.pkl
├── vectorizer.pkl
├── app.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone this repository:

```bash
git clone https://github.com/MuhammadTamami/fake-news-detection-system.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run Flask API

```bash
python app.py
```

---

## API Endpoint

### Home

```bash
GET /
```

---

### Prediction

```bash
POST /predict
```

Example JSON:

```json
{
    "text": "Donald Trump said the economy is growing rapidly according to recent reports."
}
```

Example Response:

```json
{
    "Prediction": "Real News"
}
```

---

## Dataset

Dataset source from Kaggle Fake News Dataset.

---

## Author

Muhammad Tamami