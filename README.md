# Fake News Detector

A full-stack web application that classifies news articles as real or fake using a machine learning model trained on the [Fake and Real News Dataset](https://www.kaggle.com/datasets/hassanamin/textdb3). Users paste a URL into the React frontend, which sends it to a Flask API that scrapes the article, vectorizes the text, and returns a prediction.

## How It Works

1. User pastes an article URL into the React frontend
2. Flask backend scrapes the article's text using BeautifulSoup
3. Text is vectorized using a TF-IDF vectorizer (same one used during training) and put through the model
4. The trained classifier predicts REAL or FAKE with a confidence score
5. Result is returned to the frontend and displayed to the user

## Tech Stack

- **Frontend:** React, Next.js, TypeScript, Tailwind CSS
- **Backend:** Flask, Python
- **Machine Learning:** scikit-learn, pandas, TF-IDF vectorization
- **Scraping:** BeautifulSoup

## Model Comparison

Four classifiers were trained and compared on the same train/test split to evaluate performance:

| Model | Accuracy |
|---|---|
| Naive Bayes | ~92% |
| SVM (linear kernel) | ~93% |
| Logistic Regression | ~92% |
| Passive Aggressive Classifier | ~92% |

The final model was selected based on highest accuracy and the ability to output calibrated confidence scores via `predict_proba`.

>[!NOTE]
>All four models performed similarly, with accuracy scores clustered within about half a percentage point of each other (92.6–93.2%). Given how close the results were, the final decision came down to small margins rather than one model dramatically outperforming the rest. SVM was ultimately selected for having the highest accuracy and for using a more rigorous decision boundary calculation compared to the simpler models tested.

## Architecture

React   →  Flask API   →  scikit-learn model

↓

BeautifulSoup scraper

The frontend and backend run as separate processes communicating over HTTP. The Flask API handles all scraping, vectorization, and inference; React is responsible only for the UI, accepting URLs and displaying results.

## Running Locally
> [!TIP]
> Use split terminals to run at the same time

##Bash Commands
**Backend**
```bash
pip install -r requirements.txt
python app.py
```

**Frontend**
```bash
npm install
npm run dev
```

## What I Learned

- Connecting a Python ML backend to a React frontend via a REST API
- Debugging cross-origin (CORS) issues between separate frontend/backend servers
- Comparing multiple classification algorithms on the same dataset to make a data-driven model choice
- Managing Python virtual environments and dependency requirements for reproducible builds

## Future Improvements

- Add error handling for sites that block scrapers
- Expand training data beyond the current dataset for better generalization
- Add social media link functionality
