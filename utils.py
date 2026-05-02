def generate_health_recommendation(risk_levels, disease_list):
    if not risk_levels or not disease_list:
        return "No health data available yet."

    if "High" in risk_levels:
        return "Please consult a specialist immediately based on your recent high-risk prediction."
    elif "Medium" in risk_levels:
        return "Some moderate risk patterns were detected. Consider regular health checkups."
    else:
        return "You're currently in good health based on predictions. Keep following a healthy lifestyle."

def generate_lifestyle_advice(risk_levels):
    if "High" in risk_levels:
        return "Avoid processed food, reduce sugar, quit smoking, and start a low-impact exercise plan."
    elif "Medium" in risk_levels:
        return "Increase physical activity, improve sleep quality, and reduce stress."
    else:
        return "Maintain a balanced diet, stay active, and schedule yearly checkups."

def get_recommendations(prediction):
    recommendations = []

    if prediction.disease == "Diabetes":
        recommendations.append("Maintain a low-sugar, high-fiber diet.")
        recommendations.append("Exercise at least 30 mins daily.")
        recommendations.append("Monitor blood sugar regularly.")

    elif prediction.disease == "Heart Disease":
        recommendations.append("Avoid high cholesterol and fatty foods.")
        recommendations.append("Reduce stress and monitor blood pressure.")
        recommendations.append("Quit smoking and limit alcohol intake.")

    elif prediction.disease == "Liver Disease":
        recommendations.append("Avoid alcohol and processed foods.")
        recommendations.append("Get hepatitis vaccinations.")
        recommendations.append("Maintain a healthy weight.")

    elif prediction.disease == "Breast Cancer":
        recommendations.append("Schedule regular mammograms.")
        recommendations.append("Conduct self-examinations monthly.")
        recommendations.append("Maintain a healthy diet and exercise.")

    elif prediction.disease == "Lung Cancer":
        recommendations.append("Avoid smoking and secondhand smoke.")
        recommendations.append("Avoid exposure to carcinogens.")
        recommendations.append("Get regular screenings if high risk.")

    else:
        recommendations.append("Maintain a healthy lifestyle.")
        recommendations.append("Consult a doctor if you feel unwell.")

    return recommendations


# utils.py

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io

def generate_prediction_pdf(prediction, user):
    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    
    # Header
    p.setFont("Helvetica-Bold", 16)
    p.drawString(100, 750, "HealthPlus Prediction Report")

    # Patient Info
    p.setFont("Helvetica", 12)
    p.drawString(50, 710, f"Name: {user.name}")
    p.drawString(50, 690, f"Email: {user.email}")
    p.drawString(50, 670, f"Date: {prediction.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")

    # Prediction Info
    p.drawString(50, 630, f"Disease: {prediction.disease}")
    p.drawString(50, 610, f"Result: {prediction.result}")
    p.drawString(50, 590, f"Risk Level: {prediction.risk_level}")

    # Input Features
    p.setFont("Helvetica-Bold", 12)
    p.drawString(50, 550, "Input Features:")
    p.setFont("Helvetica", 10)
    y = 530
    for key, value in prediction.get_input_features_with_names().items():
        p.drawString(60, y, f"{key}: {value}")
        y -= 15
        if y < 100:
            p.showPage()
            y = 750

    # Doctor Advice / Recommendations
    p.setFont("Helvetica-Bold", 12)
    p.drawString(50, y - 30, "Doctor Advice / Recommendations:")
    p.setFont("Helvetica", 10)
    advice = get_recommendations(prediction)
    for line in advice:
        y -= 15
        p.drawString(60, y, f"- {line}")
        if y < 100:
            p.showPage()
            y = 750

    p.save()
    buffer.seek(0)
    return buffer
