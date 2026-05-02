# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
import joblib

# Load your dataset
df = pd.read_csv('datasets/heart.csv')  # Adjust filename if needed

# Split features and target
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

# Define column types
numerical = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']
categorical = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

# Preprocessing
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)
])

# Full pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# Train
pipeline.fit(X, y)

# Save the full pipeline
joblib.dump(pipeline, 'static/models/model_pipeline.pkl')

print("✅ Model pipeline saved as model_pipeline.pkl")
