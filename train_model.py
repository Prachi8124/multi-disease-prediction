# train_models.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# -------------------------------
# Diabetes model
df_diabetes = pd.read_csv('datasets/diabetes.csv')  # change to your path
X_diabetes = df_diabetes.drop('Outcome', axis=1)    # 'Outcome' is target
y_diabetes = df_diabetes['Outcome']

model_diabetes = RandomForestClassifier()
model_diabetes.fit(X_diabetes, y_diabetes)

joblib.dump(model_diabetes, 'static/models/diabetes_model.pkl')
print("✅ Diabetes model trained & saved!")

# -------------------------------
# Heart model
df_heart = pd.read_csv('datasets/heart.csv')        # change to your path
X_heart = df_heart.drop('target', axis=1)           # 'target' is target
y_heart = df_heart['target']

model_heart = RandomForestClassifier()
model_heart.fit(X_heart, y_heart)

joblib.dump(model_heart, 'static/models/heart_model.pkl')
print("✅ Heart model trained & saved!")

# -------------------------------
# Liver model
df_liver = pd.read_csv('datasets/liver.csv')        # change to your path
X_liver = df_liver.drop('target', axis=1)
y_liver = df_liver['target']

model_liver = RandomForestClassifier()
model_liver.fit(X_liver, y_liver)

joblib.dump(model_liver, 'static/models/liver_model.pkl')
print("✅ Liver model trained & saved!")

# -------------------------------
# Kidney model (example)
df_kidney = pd.read_csv('datasets/kidney.csv')      # change to your path
X_kidney = df_kidney.drop('target', axis=1)
y_kidney = df_kidney['target']

model_kidney = RandomForestClassifier()
model_kidney.fit(X_kidney, y_kidney)

joblib.dump(model_kidney, 'static/models/kidney_model.pkl')
print("✅ Kidney model trained & saved!")

# -------------------------------
# Breast cancer model (example)
df_breast = pd.read_csv('datasets/breast_cancer.csv')   # change to your path
X_breast = df_breast.drop('target', axis=1)
y_breast = df_breast['target']

model_breast = RandomForestClassifier()
model_breast.fit(X_breast, y_breast)

joblib.dump(model_breast, 'static/models/breast_model.pkl')
print("✅ Breast cancer model trained & saved!")

# -------------------------------

print("\n🎉 All models trained & saved in static/models/")