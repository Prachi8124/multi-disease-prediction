from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime
import json

db = SQLAlchemy()


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150))
    email = db.Column(db.String(150), unique=True)
    contact = db.Column(db.Integer)
    password = db.Column(db.String(150))
    dob = db.Column(db.Date)                  # Date of Birth
    gender = db.Column(db.String(10))         # Male/Female/Other
    height = db.Column(db.Float)              # cm
    weight = db.Column(db.Float)              # kg
    blood_group = db.Column(db.String(10))
    known_conditions = db.Column(db.String(500))
    allergies = db.Column(db.String(500))
    notifications = db.Column(db.String(50), default="email")
    joined_date = db.Column(db.DateTime, default=datetime.utcnow)  
    last_active = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow) 
    predictions = db.relationship('Prediction', backref='user', lazy=True)


class Admin(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
        

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    disease = db.Column(db.String(100), nullable=False)
    result = db.Column(db.String(100), nullable=False)
    input_data = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    risk_level = db.Column(db.String(50))  # ✅ Add this line

    def get_input_features_with_names(self):
        try:
            return json.loads(self.input_data)
        except:
            return {}

    @property
    def risk(self):
        return self.risk_level

    @risk.setter
    def risk(self, value):
        self.risk_level = value

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    message = db.Column(db.Text, nullable=False) 
    created_at = db.Column(db.DateTime, default=db.func.now()) 
