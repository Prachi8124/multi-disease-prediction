# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import joblib

# Load your CSV file (make sure it exists and is in the same folder)
df = pd.read_csv(r'D:\python code\my Multi disease prediction system\datasets\disease_symptoms.csv')
df.dropna(inplace=True)

# Clean text data
df['symptoms'] = df['symptoms'].str.lower().str.strip()
df['disease'] = df['disease'].str.strip()

df.drop_duplicates(inplace=True)


# TF-IDF vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['symptoms'])

# Train KNN model
model = NearestNeighbors(n_neighbors=5, metric='cosine')
model.fit(X)

# Save model and vectorizer
joblib.dump(model, r'D:\python code\my Multi disease prediction system\static\models\knn_model.pkl')
joblib.dump(vectorizer, r'D:\python code\my Multi disease prediction system\static\models\tfidf_vectorizer.pkl')

# Save cleaned data (useful for Flask app)
df.to_csv(r'D:\python code\my Multi disease prediction system\datasets\cleaned_symptom_data.csv', index=False)

print("✅ Model, vectorizer, and cleaned data saved.")
