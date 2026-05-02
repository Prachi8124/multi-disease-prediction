import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import joblib

# Load dataset
df = pd.read_csv("D:/python code/my Multi disease prediction system/datasets/lung_cancer.csv")

# Encode categorical (YES/NO, Gender etc. को numbers में बदलना)
df = df.apply(lambda col: col.astype('category').cat.codes if col.dtypes == 'object' else col)

# Select only required 8 features
selected_features = [
    "AGE",
    "SMOKING",
    "YELLOW_FINGERS",
    "ALCOHOL CONSUMING",
    "COUGHING",
    "SHORTNESS OF BREATH",
    "CHEST PAIN",
    "WHEEZING"
]

X = df[selected_features]
y = df["LUNG_CANCER"]

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, "D:/python code/my Multi disease prediction system/static/models/lung_model.pkl")

print("✅ Lung Cancer model trained with 8 features and saved")
