import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np

# Load dataset
data = pd.read_csv('datasets/Liver_disease_data.csv', header=None, skiprows=1)

# Set column names
data.columns = [
    'Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase',
    'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Total_Proteins',
    'Albumin', 'Albumin_and_Globulin_Ratio', 'Dataset'
]

# Convert Albumin_and_Globulin_Ratio to numeric & fill missing
data['Albumin_and_Globulin_Ratio'] = pd.to_numeric(data['Albumin_and_Globulin_Ratio'], errors='coerce')
data['Albumin_and_Globulin_Ratio'] = data['Albumin_and_Globulin_Ratio'].fillna(data['Albumin_and_Globulin_Ratio'].median())

# Keep only Dataset values 1 or 2, then map
data = data[data['Dataset'].isin([1,2])]
data['Dataset'] = data['Dataset'].map({1:1, 2:0}).astype(int)

print("Unique Gender values before encoding:", data['Gender'].unique())

# If values are numbers like 0/1, map back to Male/Female before encoding
# Else, keep as is
if data['Gender'].dtype != object and np.issubdtype(data['Gender'].dtype, np.number):
    # example: 1 => Male, 0 => Female (or whatever your original was)
    data['Gender'] = data['Gender'].map({1: 'Male', 0: 'Female'})
    
# Encode Gender cleanly
le = LabelEncoder()
le.fit(['Male', 'Female'])  # force both
data['Gender'] = le.transform(data['Gender'].astype(str))

# Split & train
X = data.drop('Dataset', axis=1)
y = data['Dataset']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save
joblib.dump(model, 'static/models/liver_model.pkl')
joblib.dump(le, 'static/models/gender_encoder.pkl')

print("✅ Model and encoder saved successfully!")
