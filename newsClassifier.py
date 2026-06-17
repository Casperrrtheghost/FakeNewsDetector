import numpy as np
import pandas as pd
import itertools
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import kagglehub

print("Getting Kaggle dataset...")
# Download latest version
path = kagglehub.dataset_download("hassanamin/textdb3")

print("Path to dataset files:", path)

#cop the data
print("copping the data...")
df = pd.read_csv('/Users/Casper/.cache/kagglehub/datasets/hassanamin/textdb3/versions/1/fake_or_real_news.csv')

df.shape
df.head()

labels = df.label
labels.head()

#split for training and testing type shii
import random
print("Splitting that hoe")

x_train,x_test,y_train,y_test = train_test_split(df['text'], labels, test_size=0.25, random_state=7)

#identify stop words with TF-IDF
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

tfidf_train = tfidf_vectorizer.fit_transform(x_train)
tfidf_test = tfidf_vectorizer.transform(x_test)

#initialize passiveAggressive Clsssifier
print("Training Model...")
pac = PassiveAggressiveClassifier(max_iter=50)
pac.fit(tfidf_train, y_train)

#Train other models for comparison (SVC, Logistic Regression, MultinomialNB)
models = {
    "Naive Bayes": MultinomialNB(),
    "SVC": SVC(kernel='linear', probability=True),
    "Logistic Regression": LogisticRegression(max_iter=2000, solver='liblinear'),
    "Passive Aggressive": pac
}

results = {}

for name, model in models.items():
    print(f"*** Training {name}...")
    model.fit(tfidf_train, y_train)

    y_pred = model.predict(tfidf_test)
    score = accuracy_score(y_test, y_pred)

    results[name] = {
        "model": model,
        "accuracy": score
    }

    #Finally the prediction!
    y_pred = pac.predict(tfidf_test)
    score = accuracy_score(y_test, y_pred)

    print(f'{name} Accuracy: {round(score*100,2)}%')
    confusion_matrix(y_test, y_pred, labels=['FAKE', 'REAL'])


best_name = max(results, key=lambda name: results[name]['accuracy'])
best_model = results[best_name]["model"]

print(f'Using {best_name} bc its fire and accurate asf {round(results[best_name]["accuracy"]*100,2)}%')
#save model as pkl file
print("Saving Model....")
joblib.dump(best_model, 'news_classifier.pkl')
joblib.dump(tfidf_vectorizer, 'vectorizer.pkl')
print("Done!!!")