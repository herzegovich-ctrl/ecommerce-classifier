import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# KONFIGURACIJA
DATA_PATH = 'IMLP4_TASK_03-products.csv'
MODEL_PATH = 'model_pipeline.pkl'

def clean_text(text):
    """Funkcija za osnovno čišćenje teksta."""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def train():
    print(" Učitavanje podataka...")
    df = pd.read_csv(DATA_PATH)
    
    # Sređivanje kolona
    df.columns = [c.strip().replace(' ', '_').lower() for c in df.columns]
    
    # Čišćenje
    df = df.dropna(subset=['product_title', 'category_label'])
    df['clean_title'] = df['product_title'].apply(clean_text)
    
    X = df['clean_title']
    y = df['category_label']
    
    # Podela
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(" Treniranje modela (LinearSVC)...")
    # Pipeline: TF-IDF + LinearSVC (najbolji za tekst)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2))),
        ('clf', LinearSVC(dual='auto'))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Evaluacija
    score = pipeline.score(X_test, y_test)
    print(f" Model istreniran! Tačnost na test setu: {score:.4f}")
    
    # Čuvanje modela
    joblib.dump(pipeline, MODEL_PATH)
    print(f" Model sačuvan kao '{MODEL_PATH}'")

if __name__ == "__main__":
    train()