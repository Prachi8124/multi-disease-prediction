from flask import Flask, Blueprint, render_template, render_template_string, request, redirect, url_for, jsonify, flash, Response, send_file, abort
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_migrate import Migrate
from sqlalchemy import func
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User, Prediction, Admin, Feedback
from admin_routes import admin_bp

from utils import generate_prediction_pdf, get_recommendations

import os
import json
import pickle
import joblib
import cv2
import pandas as pd
import numpy as np
import tensorflow as tf
import traceback
from datetime import datetime, date

# Optional (used by chatbot section)
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from rapidfuzz import process  # fuzzy match

# Use tensorflow.keras instead of standalone keras to avoid conflicts
from keras.models import load_model
from keras.preprocessing import image

# -------------------- App Config --------------------
app = Flask(__name__)
app.secret_key = '9160b9fe81d61d458f9c107a2c61f3b66d10f5413e7d6f2cd30077daebed9783'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# DB / Migrate
db.init_app(app)
migrate = Migrate(app, db)

# Blueprints
app.register_blueprint(admin_bp)

# Login Manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    # Try fetching as User first, if not found try Admin
    return User.query.get(int(user_id)) or Admin.query.get(int(user_id))

# -------------------- One-time init --------------------
with app.app_context():
    db.create_all()
    print("✅ Database initialized.")
    print("🔍 Registered routes:")
    for rule in app.url_map.iter_rules():
        print(rule)

# -------------------- Model Paths --------------------
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, 'static', 'models')

# Symptom-based search (TF-IDF + KNN over dataframe)
#VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')#
#DISEASE_MODEL_PATH = os.path.join(MODEL_DIR, 'knn_model.pkl')#
#SYMPTOM_DF_PATH = os.path.join(MODEL_DIR, 'cleaned_symptom_data.csv')#

# Disease models
DIABETES_MODEL_PATH = os.path.join(MODEL_DIR, 'diabetes_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
HEART_MODEL_PATH = os.path.join(MODEL_DIR, 'model_pipeline.pkl')
LIVER_MODEL_PATH = os.path.join(MODEL_DIR, 'liver_model.pkl')
LUNG_MODEL_PATH = os.path.join(MODEL_DIR, 'lung_model.pkl')
GENDER_ENCODER_PATH = os.path.join(MODEL_DIR, 'gender_encoder.pkl')

# Chatbot / FAISS
FAISS_PATH = os.path.join('static', 'models', 'my_index.faiss')
CHUNKS_PATH = os.path.join('static', 'models', 'chunks.pkl')

df = pd.read_csv(r'D:\python code\Multi disease prediction system\datasets\cleaned_symptom_data.csv')
vectorizer = joblib.load('static/models/tfidf_vectorizer.pkl')
disease_model = joblib.load('static/models/knn_model.pkl')

# -------------------- Load Assets Safely --------------------
# Load symptom search assets
#vectorizer = joblib.load(VECTORIZER_PATH) if os.path.exists(VECTORIZER_PATH) else None#
#disease_model = joblib.load(DISEASE_MODEL_PATH) if os.path.exists(DISEASE_MODEL_PATH) else None#
#df = pd.read_csv(SYMPTOM_DF_PATH) if os.path.exists(SYMPTOM_DF_PATH) else pd.DataFrame()#

# Load ML models
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
diabetes_model = joblib.load(DIABETES_MODEL_PATH) if os.path.exists(DIABETES_MODEL_PATH) else None
heart_model = joblib.load(HEART_MODEL_PATH) if os.path.exists(HEART_MODEL_PATH) else None
liver_model = joblib.load(LIVER_MODEL_PATH) if os.path.exists(LIVER_MODEL_PATH) else None
lung_model = joblib.load(LUNG_MODEL_PATH) if os.path.exists(LUNG_MODEL_PATH) else None

# Gender encoder (optional)
try:
    gender_encoder = joblib.load(GENDER_ENCODER_PATH) if os.path.exists(GENDER_ENCODER_PATH) else None
except Exception:
    gender_encoder = None

# -------------------- Chatbot Init --------------------
GEMINI_API_KEY = "AIzaSyBc_ng3DOZwqBwZRMrj77B6f1xaTbCYrxs"
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-2.5-flash")
else:
    gemini_model = None

faiss_index = faiss.read_index(FAISS_PATH) if os.path.exists(FAISS_PATH) else None
if os.path.exists(CHUNKS_PATH):
    with open(CHUNKS_PATH, 'rb') as f:
        chunks = pickle.load(f)
else:
    chunks = []

embedder = SentenceTransformer("paraphrase-MiniLM-L3-v2") if (faiss_index is not None) else None
chat_history = []
current_topic = None

# Helper for chatbot
def extract_question(c):
    if "A:" in c:
        q = c.split("A:")[0]
    else:
        q = c
    return q.replace("Q:", "").strip()

stored_questions = [extract_question(c) for c in chunks] if chunks else []

# -------------------- Prediction from symptoms --------------------
BASE_DIR = r"D:\python code\Multi disease prediction system"
MODEL_DIR = os.path.join(BASE_DIR, "static", "models")
CLEANED_DATA_PATH = os.path.join(BASE_DIR, "datasets", "cleaned_symptom_data.csv")

# Load models/data at startup
def load_models():
    global vectorizer, disease_model, df
    try:
        disease_model = joblib.load(os.path.join(MODEL_DIR, "knn_model.pkl"))
        vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
        df = pd.read_csv(CLEANED_DATA_PATH)
        print("✅ Models and data loaded successfully!")
    except Exception as e:
        print("❌ Error loading models/data:", e)

# -------------------- Routes --------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/index', methods=['GET', 'POST'])
@login_required
def predict():
    result = ""
    symptoms = ""
    if request.method == 'POST':
        symptoms = request.form['symptoms'].lower().strip()
        if not symptoms:
            result = "⚠️ Please enter symptoms."
        else:
            try:
                input_vec = vectorizer.transform([symptoms])
                distances, indices = disease_model.kneighbors(input_vec)

                results = []
                seen_diseases = set()

                for idx in indices[0]:
                    row = df.iloc[idx]
                    disease = row['disease']
                    if disease not in seen_diseases:
                        seen_diseases.add(disease)
                        results.append(f"<b>{disease}</b><br>Symptoms: {row['symptoms']}<br><br>")

                if results:
                    result = "🔍 Possible Diseases:<br><br>" + "".join(results)
                else:
                    result = "❗ No matching diseases found."

            except Exception as e:
                result = f"Error: {str(e)}"
    return render_template('index.html', result=result, symptoms=symptoms)


@app.route("/check_login_status")
def check_login_status():
    return {"logged_in": current_user.is_authenticated}

# -------------------- Chatbot Endpoints --------------------
@app.route('/chatbot', methods=['POST'])
@login_required
def chatbot():
    if not current_user.is_authenticated:
        return "⚠️ Please login to use the chatbot.", 401
    
    global current_topic

    user_question = request.form.get("msg", "").strip()
    uq_lower = user_question.lower()

    # Small talk
    small_talk_replies = {
        "hi": "Hi! 👋 How can I help you today?",
        "hello": "Hello! 😊 How can I help you today?",
        "hey": "Hey! 👋 What would you like to ask?",
        "thanks": "You're welcome! 😊",
        "thank you": "Happy to help! 🙏",
        "bye": "Goodbye! Have a great day! 👋",
    }
    if uq_lower in small_talk_replies:
        reply = small_talk_replies[uq_lower]
        _remember(user_question, reply)
        return reply

    # Detect disease keywords
    disease_keywords = ["diabetes", "heart disease", "parkinson", "breast cancer", "liver disease"]
    for disease in disease_keywords:
        if disease in uq_lower:
            current_topic = disease
            break

    # Rewrite vague follow-ups
    if current_topic:
        if "prevent" in uq_lower:
            used_question = f"How to prevent {current_topic}?"
        elif "symptom" in uq_lower:
            used_question = f"What are the symptoms of {current_topic}?"
        elif "treatment" in uq_lower:
            used_question = f"What are the treatments for {current_topic}?"
        elif "cause" in uq_lower:
            used_question = f"What causes {current_topic}?"
        else:
            used_question = user_question
    else:
        used_question = user_question

    # Fuzzy match
    try:
        if stored_questions:
            best_match, score, _ = process.extractOne(used_question, stored_questions)
        else:
            best_match, score = used_question, 0
    except Exception:
        best_match, score = used_question, 0

    if score and score > 80:
        used_question = best_match

    # Embedding + FAISS
    if embedder is not None and faiss_index is not None:
        q_emb = embedder.encode([used_question]).astype("float32")
        D, I = faiss_index.search(q_emb, k=1)
        distance = float(D[0][0])
        context = chunks[int(I[0][0])] if distance <= 1.0 and chunks else ""
    else:
        context = ""

    # Short history (last 4 turns)
    history_text = ""
    for turn in chat_history[-4:]:
        history_text += f"{turn['role']}: {turn['content']}\n"

    # Build prompt safely (no nested triple quotes issue)
    if context:
        prompt = f"""
You are a helpful medical chatbot. Use the following context to help the user,
but do not mention the source or that you used a context.

Context:
{context}

Conversation so far:
{history_text}

User question: {used_question}

Answer in short, clear bullet points. Add a brief disclaimer that this is not medical advice.
"""
    else:
        prompt = f"""
You are a helpful medical assistant chatbot. Answer naturally, clearly and briefly.

Rules:
-  Do NOT generate or use HTML, CSS, <tags>, or styling.
- Do NOT return code blocks or markdown (no ```).
- Only return plain text.
- If user asks for definition → reply in 2–3 short natural sentences.
- If user asks about symptoms, causes, treatment, prevention:
   * Start with one short intro sentence.
   * Then give each point on a new line.
   * Each point MUST start with: • (bullet).
- Keep answers short. No long paragraphs.
- Always end with this line exactly:
Disclaimer: This is not medical advice. Please consult a doctor for proper guidance.

Examples:
User: symptoms of diabetes?
Answer:
Diabetes can cause several symptoms.\\n
• FREQUENT URINATION: You may need to pee more often.\\n
• EXCESSIVE THIRST: You may feel very thirsty.\\n
• UNEXPLAINED WEIGHT LOSS: You may lose weight without trying.\\n
<span style='color:red;'>Disclaimer: This is not medical advice. Please consult a doctor for proper guidance.</span>
Do not generate long paragraphs. Keep all answers short and clear.
Note: follow this example's formate strictly.


Conversation so far:
{history_text}

User question: {used_question}

Answer:
"""

    # Ask Gemini
    try:
        if gemini_model is None:
            raise RuntimeError("Gemini API key not configured.")
        response = gemini_model.generate_content(
            prompt,
            generation_config={"max_output_tokens": 220, "temperature": 0.3},
        )
        answer = response.text.strip()
    except Exception:
        answer = "Sorry, I couldn't generate a response right now."

    _remember(user_question, answer)
    return answer


def _remember(user, bot):
    chat_history.append({"role": "user", "content": user})
    chat_history.append({"role": "bot", "content": bot})


# ----------------------------------- Auth ----------------------------------- #
# ---------- Registration ----------
from werkzeug.security import generate_password_hash

@app.route('/register', methods=['GET', 'POST'])
def register():
    error = None
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        raw_password = request.form['password']
        confirm_password = request.form['confirm_password']

        if raw_password != confirm_password:
            error = "Passwords do not match!"
        elif User.query.filter_by(email=email).first():
            error = "Email already registered!"
        else:
            hashed_password = generate_password_hash(raw_password)

            user = User(
                name=name,
                email=email,
                password=hashed_password,
                joined_date=datetime.utcnow(),
                last_active=datetime.utcnow(),
            )
            db.session.add(user)
            db.session.commit()
            return redirect(url_for('login'))

    return render_template('register.html', error=error)

# ---------- Login ----------
from werkzeug.security import check_password_hash

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email'].strip()
        password = request.form['password'].strip()

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            user.last_active = datetime.utcnow()
            db.session.commit()
            login_user(user)
            return redirect(url_for('index'))
        else:
            flash("Invalid email or password", "danger")

    return render_template('login.html')

# ---------- Logout----------
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


# ---------- User Forget Password ----------
@app.route("/forget_password", methods=["GET", "POST"])
def forget_password():   # ✅ function ka naam
    if request.method == "POST":
        email = request.form.get("email")
        user = User.query.filter_by(email=email).first()

        if not user:
            flash("Email not found!", "danger")
            return redirect(url_for("forget_password"))   # ✅ yahi naam function ka

        flash("Email verified! Please reset your password.", "success")
        return redirect(url_for("reset_password", user_id=user.id))  # ✅ yahi naam function ka

    return render_template("forget_pass.html")   # ✅ template file ka naam


# ---------- User Reset Password ----------
@app.route("/reset_password/<int:user_id>", methods=["GET", "POST"])
def reset_password(user_id):   # ✅ function ka naam
    user = User.query.get_or_404(user_id)

    if request.method == "POST":
        new_password = request.form.get("new_password")
        confirm_password = request.form.get("confirm_password")

        if new_password != confirm_password:
            flash("Passwords do not match!", "danger")
            return redirect(url_for("reset_password", user_id=user.id))  # ✅ same name

        user.password = generate_password_hash(new_password)
        db.session.commit()
        flash("Password reset successfully! Please login again.", "success")
        return redirect(url_for("login"))

    return render_template("reset_pass.html", user=user)   # ✅ template file ka naam


# -------------------------------- History / Dashboard ----------------------- #
@app.route('/history')
@login_required
def history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()
    return render_template('history.html', predictions=predictions)


@app.route('/about')
def about():
    return render_template('about.html')


# ---------------- Utility Functions ---------------- #
# --- PDF Download route ---
from flask import send_file, render_template
from flask_login import login_required, current_user
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4, letter
from reportlab.pdfgen import canvas
from datetime import date
from sqlalchemy import func
import io, json

# --- ORM model import karo
@app.route('/download_report/<int:prediction_id>')
def download_report(prediction_id):
    # ✅ ORM use karenge instead of sqlite3
    record = Prediction.query.filter_by(id=prediction_id, user_id=current_user.id).first()

    if not record:
        return "Record not found", 404

    disease, risk, date_val = record.disease, record.risk_level, record.timestamp.strftime('%Y-%m-%d')

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    # Heading
    story.append(Paragraph("<b>Medical Prediction Report</b>", styles["Title"]))
    story.append(Spacer(1, 20))

    # Details
    story.append(Paragraph(f"<b>Disease:</b> {disease}", styles["Normal"]))
    story.append(Paragraph(f"<b>Risk Level:</b> {risk}", styles["Normal"]))
    story.append(Paragraph(f"<b>Date:</b> {date_val}", styles["Normal"]))
    story.append(Spacer(1, 20))

    # Recommendations
    recommendations_data = {
        "Diabetes": {
            "Low": "Maintain your current routine and monitor sugar monthly.",
            "Moderate": "Consult doctor, reduce sugar, exercise 5 days/week.",
            "High": "Urgent medical care required. Strict diet + daily monitoring."
        },
        "Heart Disease": {
            "Low": "Keep cholesterol under control, exercise regularly.",
            "Moderate": "Schedule a check-up, follow a low-salt diet.",
            "High": "Consult cardiologist immediately, no smoking/alcohol."
        },
        "Liver Disease": {
            "Low": "Avoid alcohol and unnecessary medicines.",
            "Moderate": "Monitor liver enzymes, avoid oily food.",
            "High": "Urgent specialist care required, strict diet needed."
        },
        "Breast Cancer": {
            "Low": "Do regular screenings and self-exams.",
            "Moderate": "Consult specialist, mammography suggested.",
            "High": "Oncologist consultation & biopsy required urgently."
        },
        "Lung Cancer": {
            "Low": "Avoid pollutants, quit smoking.",
            "Moderate": "Chest X-ray and consult specialist.",
            "High": "CT scan and oncology referral urgently needed."
        }
    }

    if disease in recommendations_data and risk in recommendations_data[disease]:
        story.append(Paragraph("<b>Recommendation:</b>", styles["Heading2"]))
        story.append(Paragraph(recommendations_data[disease][risk], styles["Normal"]))

    doc.build(story)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"report_{disease}_{date_val}.pdf",
        mimetype="application/pdf"
    )

@app.route('/download_full_report')
@login_required
def download_full_report():
    # Current user ke sare predictions fetch karo
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()

    if not predictions:
        return "No reports available", 404

    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)

    # Title
    p.setFont("Helvetica-Bold", 18)
    p.drawString(150, 770, "Complete Health Prediction Report")

    y = 730  # Starting Y coordinate
    p.setFont("Helvetica", 12)

    for prediction in predictions:
        p.drawString(50, y, f"ID: {prediction.id}")
        p.drawString(120, y, f"Disease: {prediction.disease}")
        p.drawString(300, y, f"Risk: {prediction.risk_level}")
        p.drawString(450, y, f"Date: {prediction.timestamp.strftime('%Y-%m-%d')}")

        y -= 25

        # Agar page khatam ho jaye to new page
        if y < 50:
            p.showPage()
            p.setFont("Helvetica", 12)
            y = 750

    p.save()
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="full_report.pdf",
        mimetype="application/pdf"
    )

#----------Dashboard untouched-----------
@app.route('/dashboard')
@login_required
def dashboard():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()

    total_predictions = len(predictions)

    today = date.today()
    todays_predictions = (
        Prediction.query.filter_by(user_id=current_user.id)
        .filter(func.date(Prediction.timestamp) == today)
        .count()
    )

    # Disease counts
    disease_counts = {}
    for p in predictions:
        if p.disease:
            disease_counts[p.disease] = disease_counts.get(p.disease, 0) + 1

    disease_risk_data = [{'disease': d, 'count': c} for d, c in disease_counts.items()]
    top_disease = max(disease_counts.items(), key=lambda x: x[1])[0] if disease_counts else "N/A"

    # Monthly counts
    month_counts = {}
    for p in predictions:
        if p.timestamp:
            month_name_str = p.timestamp.strftime('%B')
            month_counts[month_name_str] = month_counts.get(month_name_str, 0) + 1

    from calendar import month_name as _month_name
    all_months = list(_month_name)[1:]
    monthly_labels = [m for m in all_months if m in month_counts]
    monthly_values = [month_counts[m] for m in monthly_labels]

    # Risk distribution
    risk_counts_dict = {'Low': 0, 'Moderate': 0, 'High': 0}
    for p in predictions:
        if p.risk_level in risk_counts_dict:
            risk_counts_dict[p.risk_level] += 1

    risk_levels = ["Low", "Moderate", "High"]
    risk_counts = [risk_counts_dict.get(r, 0) for r in risk_levels]
    overall_risk = max(risk_counts_dict, key=risk_counts_dict.get) if predictions else "N/A"

    risk_class = ""
    if overall_risk.lower() == "low":
        risk_class = "risk-low"
    elif overall_risk.lower() == "moderate":
        risk_class = "risk-medium"
    elif overall_risk.lower() == "high":
        risk_class = "risk-high"

    # Disease-wise risk breakdown
    disease_wise_risk = {}
    for p in predictions:
        disease = p.disease
        risk = p.risk_level or 'Low'
        if disease not in disease_wise_risk:
            disease_wise_risk[disease] = {"High": 0, "Moderate": 0, "Low": 0}
        if risk in disease_wise_risk[disease]:
            disease_wise_risk[disease][risk] += 1

    # Latest prediction to generate recommendations
    latest_prediction = predictions[0] if predictions else None
    if latest_prediction:
        recommendation_lines = get_recommendations(latest_prediction)
        health_recommendation = recommendation_lines[0] if recommendation_lines else ''
        lifestyle_advice = recommendation_lines[1] if len(recommendation_lines) > 1 else ''
        try:
            disease_results = json.loads(latest_prediction.result)
        except Exception:
            disease_results = {}
    else:
        health_recommendation = ''
        lifestyle_advice = ''
        disease_results = {}

    # Smart Daily Recommendations (fallback)
    recommendations_data = {
        "Diabetes": {
            "Low": {"health": "Maintain your current routine. Monitor sugar levels monthly.", "lifestyle": "Continue regular physical activity and balanced diet."},
            "Moderate": {"health": "Consult a doctor for early management. Limit sugar intake.", "lifestyle": "Exercise 5 days/week, avoid sweets, and manage stress."},
            "High": {"health": "Immediate medical intervention is needed. Start medication if prescribed.", "lifestyle": "Strict diet, daily exercise, no sugary drinks, monitor glucose daily."},
        },
        "Heart Disease": {
            "Low": {"health": "Keep cholesterol and blood pressure under control.", "lifestyle": "Exercise regularly and avoid processed food."},
            "Moderate": {"health": "Schedule a heart check-up and take preventive meds.", "lifestyle": "Low-sodium diet, avoid red meat, walk daily."},
            "High": {"health": "High risk! Visit a cardiologist immediately.", "lifestyle": "No smoking, no alcohol, cardiac diet, reduce stress completely."},
        },
        "Liver Disease": {
            "Low": {"health": "Avoid unnecessary medications and alcohol.", "lifestyle": "Eat fruits and vegetables, hydrate well."},
            "Moderate": {"health": "Monitor liver enzymes and follow up with a doctor.", "lifestyle": "Avoid oily foods, reduce salt and processed meats."},
            "High": {"health": "Seek liver specialist help immediately. Potential liver damage.", "lifestyle": "Follow strict low-fat liver diet, stop alcohol completely."},
        },
        "Breast Cancer": {
            "Low": {"health": "Get regular screenings and self-exams.", "lifestyle": "Stay physically active and maintain a healthy weight."},
            "Moderate": {"health": "Consult a specialist. Consider mammography.", "lifestyle": "Limit alcohol, eat anti-inflammatory foods."},
            "High": {"health": "Urgent biopsy and oncologist consultation advised.", "lifestyle": "Follow doctor-prescribed routines and rest properly."},
        },
        "Lung Cancer": {
            "Low": {"health": "Avoid pollutants and stay alert to symptoms.", "lifestyle": "Quit smoking (if any), breathe clean air."},
            "Moderate": {"health": "Chest X-ray and specialist consult recommended.", "lifestyle": "Avoid smoke exposure, eat lung-healthy foods."},
            "High": {"health": "High risk. CT scan and oncology referral required.", "lifestyle": "Strict no-smoking, use air purifiers, complete rest."},
        },
    }

    today_recommendations = {}
    for disease in ['Diabetes', 'Heart Disease', 'Liver Disease', 'Breast Cancer', 'Lung Cancer']:
        recent = (
            Prediction.query.filter_by(user_id=current_user.id, disease=disease)
            .order_by(Prediction.timestamp.desc())
            .first()
        )
        if recent and recent.risk_level in recommendations_data[disease]:
            today_recommendations[disease] = {
                'risk_level': recent.risk_level,
                'health': recommendations_data[disease][recent.risk_level]['health'],
                'lifestyle': recommendations_data[disease][recent.risk_level]['lifestyle'],
            }



    return render_template(
        'dashboard.html',
        predictions=predictions,
        total_predictions=total_predictions,
        top_disease=top_disease,
        today_predictions=todays_predictions,
        overall_risk=overall_risk,
        risk_class=risk_class,
        disease_labels=list(disease_counts.keys()),
        disease_counts=list(disease_counts.values()),
        monthly_labels=monthly_labels,
        monthly_counts=monthly_values,
        risk_counts=risk_counts,
        health_recommendation=health_recommendation,
        lifestyle_advice=lifestyle_advice,
        disease_results=disease_results,
        disease_risk_data=disease_risk_data,
        disease_wise_risk=disease_wise_risk,
        today_recommendations=today_recommendations,
    )


# ----------------------------- Feedback ---------------------------- #

@app.route('/submit_feedback', methods=['POST'])
@login_required
def submit_feedback():
    feedback_text = request.form.get('feedback')
    print("FEEDBACK_TEXT =>", feedback_text)
    print("CURRENT_USER_ID =>", current_user.id)

    if not feedback_text.strip():
        flash("Feedback cannot be empty!", "danger")
        return redirect(url_for('dashboard'))

    # DB table ke hisaab se "message" use karo
    new_feedback = Feedback(user_id=current_user.id, message=feedback_text)

    db.session.add(new_feedback)
    db.session.commit()

    flash("Thank you for your feedback!", "success")
    return redirect(url_for('dashboard'))


@app.route('/chart-data')
@login_required
def chart_data():
    predictions = Prediction.query.filter_by(user_id=current_user.id).all()
    result = {}
    for pred in predictions:
        result[pred.disease] = result.get(pred.disease, 0) + 1
    chart_data = [{"disease": k, "count": v} for k, v in result.items()]
    return jsonify(chart_data)


# --------------------------------- DISEASE ROUTES ---------------------------- #
# ----------------- Diabetes ------------------

@app.route('/diabetes', methods=['GET', 'POST'])
@login_required
def diabetes():
    prediction_msg = None
    status = None
    if request.method == 'POST':
        try:
            if scaler is None or diabetes_model is None:
                raise RuntimeError("Diabetes model/scaler not loaded.")

            keys = [
                'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
            ]
            input_data = [float(request.form[k]) for k in keys]
            data_scaled = scaler.transform([input_data])
            pred = int(diabetes_model.predict(data_scaled)[0])

            if pred == 1:
                prediction_msg = "Positive — You might have diabetes."
                status = "positive"
                risk_level = "High"
            else:
                prediction_msg = "Negative — You are not diabetic."
                status = "negative"
                risk_level = "Low"

            # Save BEFORE returning
            new_pred = Prediction(
                user_id=current_user.id,
                disease="Diabetes",
                result=prediction_msg,
                input_data=json.dumps(dict(zip(keys, input_data))),
                risk_level=risk_level,
                timestamp=datetime.utcnow(),
            )
            db.session.add(new_pred)
            db.session.commit()

        except Exception as e:
            prediction_msg = f"Error: {e}"

    return render_template('diabetes.html', prediction=prediction_msg, status=status)

# ----------------- Heart ------------------

@app.route('/heart', methods=['GET', 'POST'])
@login_required
def heart():
    if request.method == 'POST':
        try:
            if heart_model is None:
                raise RuntimeError("Heart model not loaded.")

            input_data = {
                'Age': int(request.form['Age']),
                'RestingBP': int(request.form['RestingBP']),
                'Cholesterol': int(request.form['Cholesterol']),
                'FastingBS': int(request.form['FastingBS']),
                'MaxHR': int(request.form['MaxHR']),
                'Oldpeak': float(request.form['Oldpeak']),
                'Sex': request.form['Sex'],
                'ChestPainType': request.form['ChestPainType'],
                'RestingECG': request.form['RestingECG'],
                'ExerciseAngina': request.form['ExerciseAngina'],
                'ST_Slope': request.form['ST_Slope'],
            }

            df_input = pd.DataFrame([input_data])
            prediction_value = int(heart_model.predict(df_input)[0])
            result = (
                "Positive — You might be at risk of heart disease."
                if prediction_value == 1
                else "Negative — You are likely not at risk of heart disease."
            )
            risk_level = "High" if prediction_value == 1 else "Low"

            new_pred = Prediction(
                user_id=current_user.id,
                disease="Heart Disease",
                result=result,
                input_data=json.dumps(input_data),
                risk_level=risk_level,
                timestamp=datetime.utcnow(),
            )
            db.session.add(new_pred)
            db.session.commit()

            return render_template('heart.html', prediction=result, prediction_value=prediction_value)

        except Exception:
            return f"<pre>{traceback.format_exc()}</pre>"

    return render_template('heart.html')

# ----------------- Liver ------------------

@app.route('/liver', methods=['GET', 'POST'])
@login_required
def liver():
    prediction = None
    if request.method == 'POST':
        try:
            if liver_model is None:
                raise RuntimeError("Liver model not loaded.")

            age = float(request.form['age'])
            gender_value = request.form['gender']  # '0' or '1'

            # Map value to label
            gender_map = {'0': 'Female', '1': 'Male'}
            gender_label = gender_map.get(gender_value)
            if gender_label is None:
                raise ValueError("Invalid gender value")

            # ✅ Correct Gender Encoding (Matches Training Model)
            gender_encoded = int(gender_encoder.transform([gender_label])[0])

            # Other features
            total_bilirubin = float(request.form['total_bilirubin'])
            direct_bilirubin = float(request.form['direct_bilirubin'])
            alkaline_phosphotase = float(request.form['alkaline_phosphotase'])
            alamine_aminotransferase = float(request.form['alamine_aminotransferase'])
            aspartate_aminotransferase = float(request.form['aspartate_aminotransferase'])
            total_proteins = float(request.form['total_proteins'])
            albumin = float(request.form['albumin'])
            albumin_and_globulin_ratio = float(request.form['albumin_and_globulin_ratio'])

            input_data = [
                age, gender_encoded, total_bilirubin, direct_bilirubin,
                alkaline_phosphotase, alamine_aminotransferase, aspartate_aminotransferase,
                total_proteins, albumin, albumin_and_globulin_ratio,
            ]

            prediction_result = int(liver_model.predict([input_data])[0])
            prediction = (
                "Positive for Liver Disease" if prediction_result == 1 else "Negative for Liver Disease"
            )
            risk_level = "High" if prediction_result == 1 else "Low"

            new_pred = Prediction(
                user_id=current_user.id,
                disease="Liver Disease",
                result=prediction,
                input_data=json.dumps({
                    'age': age,
                    'gender': gender_label,
                    'total_bilirubin': total_bilirubin,
                    'direct_bilirubin': direct_bilirubin,
                    'alkaline_phosphotase': alkaline_phosphotase,
                    'alamine_aminotransferase': alamine_aminotransferase,
                    'aspartate_aminotransferase': aspartate_aminotransferase,
                    'total_proteins': total_proteins,
                    'albumin': albumin,
                    'albumin_and_globulin_ratio': albumin_and_globulin_ratio,
                }),
                risk_level=risk_level,
                timestamp=datetime.utcnow(),
            )
            db.session.add(new_pred)
            db.session.commit()

        except Exception as e:
            prediction = f"Error: {e}"
            print("❌ Liver prediction error:", e)

    return render_template('liver.html', prediction=prediction)

# ---------------- Breast Cancer ----------------
# -------- Import Statements -------- #
import os
import json
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from keras.models import load_model
from models import db, Prediction

# -------- Paths for Models -------- #
MAMMO_MODEL_PATH = r"D:\python code\Multi disease prediction system\static\models\mammo_bc.keras"
MICRO_MODEL_PATH = r"D:\python code\Multi disease prediction system\static\models\micro_bc.keras"

# Load models
mammographic_model = load_model(MAMMO_MODEL_PATH)
microscopic_model = load_model(MICRO_MODEL_PATH)

# Class names
mammographic_classes = ["Benign", "Malignant", "Normal"]  # 3 classes
microscopic_classes = ["Benign", "Malignant"]  # 2 classes

# -------- Helper Function to preprocess image -------- #
def preprocess_image(image_path, grayscale=True):
    if grayscale:   # Mammographic images → grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Image not loaded. Path error: " + image_path)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        img = np.expand_dims(img, axis=-1)  # add channel
    else:           # Microscopic images → RGB
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Image not loaded. Path error: " + image_path)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0

    img = np.expand_dims(img, axis=0)  # add batch dimension
    return img


# -------- Predict Route -------- #
@app.route('/breastcancer', methods=['GET', 'POST'])
@login_required
def breastcancer():
    prediction = None
    prediction_value = None
    risk_level = None
    probs = None  # store probabilities

    if request.method == "POST":
        try:
            model_type = request.form.get("model_type")
            uploaded_file = request.files["file"]

            if uploaded_file and uploaded_file.filename != "":
                # Save uploaded file
                filename = secure_filename(uploaded_file.filename)
                file_path = os.path.join("static", "uploads", filename)
                uploaded_file.save(file_path)

                # ----- Microscopic Model ----- #
                if model_type == "microscopic":
                    img = preprocess_image(file_path, grayscale=False)
                    preds = microscopic_model.predict(img)
                    prediction_value = int(np.argmax(preds, axis=1)[0])
                    prediction_class = microscopic_classes[prediction_value]
                    probs = preds.tolist()

                    if prediction_class == "Benign":
                        prediction = "✅ Benign (Microscopic)"
                        risk_level = "Low"
                    elif prediction_class == "Malignant":
                        prediction = "⚠️ Malignant (Microscopic)"
                        risk_level = "High"

                # ----- Mammographic Model ----- #
                elif model_type == "mammographic":
                    img = preprocess_image(file_path, grayscale=True)
                    preds = mammographic_model.predict(img)
                    prediction_value = int(np.argmax(preds, axis=1)[0])
                    prediction_class = mammographic_classes[prediction_value]
                    probs = preds.tolist()

                    if prediction_class == "Benign":
                        prediction = "✅ Benign (Mammographic)"
                        risk_level = "Low"
                    elif prediction_class == "Malignant":
                        prediction = "⚠️ Malignant (Mammographic)"
                        risk_level = "High"
                    elif prediction_class == "Normal":
                        prediction = "ℹ️ Normal (Mammographic)"
                        risk_level = "Normal"

                else:
                    raise ValueError("Invalid model type selected.")

                # Debugging info (console pe check karne ke liye)
                print(f"Model: {model_type}")
                print(f"Prediction Class: {prediction_class}")
                print(f"Probabilities: {probs}")

                # Save Prediction in DB
                new_pred = Prediction(
                    user_id=current_user.id,
                    disease="Breast Cancer",
                    result=prediction,
                    risk_level=risk_level,
                    input_data=json.dumps({
                        'model_type': model_type,
                        'filename': filename,
                        'probabilities': probs  # save raw prediction probs for debugging
                    }),
                    timestamp=datetime.utcnow(),
                )
                db.session.add(new_pred)
                db.session.commit()

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template(
        "breast_cancer.html",
        prediction=prediction,
        prediction_value=prediction_value,
        risk_level=risk_level,
        probs=probs  # pass probabilities to template
    )


# ----------------- Lung Cancer ------------------

@app.route('/lungcancer', methods=['GET', 'POST'])
@login_required
def lungcancer():
    prediction = None
    prediction_value = None

    if request.method == "POST":
        try:
            if lung_model is None:
                raise RuntimeError("Lung model not loaded.")

            age = int(request.form["age"])

            # Convert YES/NO (1/0 from form) → Dataset values (2/1)
            def yn(value):
                return 2 if int(value) == 1 else 1

            smoking = yn(request.form["smoking"])
            yellow_fingers = yn(request.form["yellow_fingers"])
            alcohol = yn(request.form["alcohol"])
            coughing = yn(request.form["coughing"])
            shortness_of_breath = yn(request.form["shortness_of_breath"])
            chest_pain = yn(request.form["chest_pain"])
            wheezing = yn(request.form["wheezing"])

            input_list = [
                age, smoking, yellow_fingers, alcohol,
                coughing, shortness_of_breath, chest_pain, wheezing,
            ]

            prediction_value = int(lung_model.predict([input_list])[0])
            prediction = (
                "⚠️ High Risk of Lung Cancer" if prediction_value == 1 else "✅ Low Risk of Lung Cancer"
            )
            risk_level = "High" if prediction_value == 1 else "Low"

            new_pred = Prediction(
                user_id=current_user.id,
                disease="Lung Cancer",
                result=prediction,
                risk_level=risk_level,
                input_data=json.dumps({
                    'age': age,
                    'smoking': smoking,
                    'yellow_fingers': yellow_fingers,
                    'alcohol': alcohol,
                    'coughing': coughing,
                    'shortness_of_breath': shortness_of_breath,
                    'chest_pain': chest_pain,
                    'wheezing': wheezing,
                }),
                timestamp=datetime.utcnow(),
            )
            db.session.add(new_pred)
            db.session.commit()

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("lung_cancer.html", prediction=prediction, prediction_value=prediction_value)

# ----------------- Edit profile ------------------

app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Dummy user data (replace with database in real app)
user = {
    "fullName": "XYZ",
    "email": "xyz@example.com",
    "phone": "1234567890",
    "bio": "Hello! I am Prachi.",
    "profilePic": "default.png"  # default picture
}

# Helper function to safely convert string to float
def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None

@app.route('/edit_profile', methods=['GET', 'POST'])
@login_required
def edit_profile():
    user = current_user  # logged-in user directly

    if request.method == 'POST':
        # Basic info
        user.name = request.form.get('name')
        user.email = request.form.get('email')
        user.contact = request.form.get('contact')

        # Password update
        password = request.form.get('password')
        if password:
            user.password = generate_password_hash(password)

        # Numeric fields
        user.height = safe_float(request.form.get('height'))
        user.weight = safe_float(request.form.get('weight'))

        # Other fields
        user.gender = request.form.get('gender')
        user.blood_group = request.form.get('blood_group')
        user.known_conditions = request.form.get('known_conditions')
        user.allergies = request.form.get('allergies')
        user.notifications = request.form.get('notifications')

        # Date of birth
        dob_str = request.form.get('dob')  # e.g. "2004-12-08"
        if dob_str:
            try:
                user.dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
            except ValueError:
                flash("Invalid date format for DOB. Use YYYY-MM-DD.", "danger")

        # Commit changes
        try:
            db.session.commit()
            flash("Profile updated successfully!", "success")
        except Exception as e:
            db.session.rollback()
            flash(f"Error updating profile: {e}", "danger")

        return redirect(url_for('edit_profile'))

    return render_template('edit_profile.html', user=user)

# ----------------- Run ------------------
if __name__ == "__main__":
    app.run(debug=True)
    load_models() 
