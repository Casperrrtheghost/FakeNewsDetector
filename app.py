from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from bs4 import BeautifulSoup
import requests

app = Flask(__name__)
CORS(app, origins="*")


#Load trained model
model = joblib.load('news_classifier.pkl')
vectorizer = joblib.load('vectorizer.pkl')


#scraper function
def scrape_article(url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    article = requests.get(url, timeout=10)
    soup = BeautifulSoup(article.text, 'html.parser')
    pars  = soup.find_all('p')
    text = ' '.join([p.get_text() for p in pars])
    return text

@app.route('/predict', methods=['POST'])
def check_news():
    data = request.get_json(force=True)
    url = data.get('url')

    if not url:
        return jsonify({'error': 'Put in a URL'}), 400
    
    try:
        #Grab article text and and vectorize with the same vectorizer used for training
        article_text = scrape_article(url)
        features = vectorizer.transform([article_text])

        #Predict with the model
        prediction = model.predict(features)[0]
        confidence = model.predict_proba(features).max()

        return jsonify({
            'prediction': 'FAKE asf' if prediction == 1 else 'REAL u good',
            'confidence': round(float(confidence) * 100,2)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
if __name__ == '__main__':
    app.run(debug=True, port=5000)

