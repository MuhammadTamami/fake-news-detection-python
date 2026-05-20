from flask import Flask, request, jsonify
import pickle
import re

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Flask App
app = Flask(__name__)

# Load Model
with open("best_model.pkl", "rb") as file:
    model = pickle.load(file)
    
# Load Vector
with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)
    
# NLP Tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Text Cleaning
def clean_text(text):
    
    text = str(text)
    
    # Lowercase
    text = text.lower()
    
    # Remove url
    text = re.sub(r'https?://\S+|www\.S+', '', text)
    
    # remove html
    text = re.sub(r'<.*?>', '', text)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)

    # remove numbers
    text = re.sub(r'\d+', '', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenization
    words = text.split()
    
    cleaned_words = []
    
    for word in words:
        
        if word not in stop_words:
            cleaned_words.append(
                stemmer.stem(word)
            )
        
    return " ".join(cleaned_words)

# Home Route 
@app.route("/")
def home():
    return "Fake News Detection API Running"

# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():
    
    data = request.get_json()
    
    news = data["text"]
    
    # Preprocessing
    cleaned_news = clean_text(news)
    
    # Vectorization
    vectorized_news = vectorizer.transform([cleaned_news])
    
    # Prediction
    prediction = model.predict(vectorized_news)
    
    result = int(prediction[0])
    
    if result == 0:
        output = "Fake News"
    else:
        output = "Real News"
        
    return jsonify({
        "Prediction": output
    })
    
# Run App
if __name__ == "__main__":
    app.run(debug=True)
    
    
    
    