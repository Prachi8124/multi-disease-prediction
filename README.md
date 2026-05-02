# Multi Disease Prediction System

A comprehensive web-based application for predicting multiple diseases using machine learning models. This system provides predictions for diabetes, heart disease, liver disease, lung cancer, and breast cancer (including mammography analysis).

## Features

### Disease Prediction Modules
- **Diabetes Prediction** - Predict diabetes risk using medical parameters
- **Heart Disease Prediction** - Cardiovascular disease risk assessment
- **Liver Disease Prediction** - Liver health assessment
- **Lung Cancer Prediction** - Lung cancer risk evaluation
- **Breast Cancer Prediction** - Breast cancer detection including:
  - Mammographic analysis (using deep learning)
  - Microscopic image analysis
- **Disease & Symptoms Prediction** - Predict diseases based on symptoms

### User Features
- User registration and authentication
- Secure login system with password reset functionality
- User dashboard with prediction history
- Edit profile functionality
- Predictions history tracking
- PDF report generation
- Feedback system

### Admin Features
- Admin authentication system
- User management
- Prediction tracking and monitoring
- Settings management
- System analytics

### Additional Features
- **Chatbot** - AI-powered chatbot using Google Generative AI for health-related queries
- **Vector Database** - FAISS-based vector search for chatbot knowledge
- **PDF Generation** - Generate detailed prediction reports
- **Recommendations** - Personalized health recommendations based on predictions

## Tech Stack

### Backend
- **Framework**: Flask
- **Database**: SQLite (with SQLAlchemy ORM)
- **Authentication**: Flask-Login
- **Database Migrations**: Flask-Migrate, Alembic

### Machine Learning
- **Deep Learning**: TensorFlow/Keras
- **ML Libraries**: scikit-learn, joblib, OpenCV
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence Transformers
- **Fuzzy Matching**: RapidFuzz

### AI/NLP
- **Generative AI**: Google Generative AI
- **Text Processing**: Sentence Transformers

### Frontend
- **HTML/CSS/JavaScript**
- **Chart Visualization**: Chart.js

### Datasets

🔹 Diabetes Dataset

https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

🔹 Heart Disease Dataset

https://www.kaggle.com/datasets/heart-disease-uci/heart-disease-uci

🔹 Liver Disease Dataset

https://www.kaggle.com/datasets/uciml/indian-liver-patient-records

🔹 Lung Cancer Dataset

https://www.kaggle.com/datasets/nareshbhat/lung-cancer

🔹 Symptom-based Disease Dataset

https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset

🔹 Breast Cancer (Microscopic Images)

https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images

🔹 Breast Cancer (Mammography Images)

https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset


## Project Structure

```
├── app.py                          # Main Flask application
├── models.py                       # Database models (User, Prediction, Admin, Feedback)
├── admin_routes.py                 # Admin routes and blueprints
├── train_model.py                  # Model training utilities
├── chatbot.py                      # Chatbot implementation
├── utils.py                        # Helper functions
├── add_column.py                   # Database column addition utility
├── creat_db.py                     # Database creation script
├── prepare_embeddings_fchatbot.py  # Chatbot embeddings preparation
├── requirements.txt                # Python dependencies
│
├── Admin/                          # Admin interface
│   ├── static/css/                # Admin stylesheets
│   └── templates/                 # Admin HTML templates
│
├── Predictions/                    # Model training scripts
│   ├── breastcancer_train_model.py
│   ├── diabetes_train_model.py
│   ├── disease_F_S_train_model.py
│   ├── heart_train_model.py
│   ├── liver_train_model.py
│   ├── lungcancer_train_model.py
│   └── mammo_bc_train_model.py
│
├── datasets/                       # Training datasets
│   ├── cleaned_symptom_data.csv
│   ├── diabetes.csv
│   ├── disease_symptoms.csv
│   ├── heart.csv
│   ├── Liver_disease_data.csv
│   └── lung_cancer.csv
│
├── dataset_images/                 # Medical images for training
│   ├── mammographic/              # Breast cancer images
│   └── microscopic/               # Microscopic images
│
├── static/                         # Frontend assets
│   ├── css/                       # Stylesheets
│   ├── js/                        # JavaScript files
│   ├── images/                    # Static images
│   ├── models/                    # Trained ML models
│   └── uploads/                   # User uploaded files
│
├── templates/                      # Flask HTML templates
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── diabetes.html
│   ├── heart.html
│   ├── liver.html
│   ├── lung_cancer.html
│   ├── breast_cancer.html
│   ├── history.html
│   ├── about.html
│   └── ...
│
├── instance/                       # Flask instance folder
├── migrations/                     # Alembic migrations
└── __pycache__/                   # Python cache files
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git (optional)

### Setup Steps

1. **Clone or Download the Project**
   ```bash
   git clone https://github.com/your-username/multi-disease-prediction.git
   cd multi-disease-prediction
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   ```

3. **Activate Virtual Environment**
   
   On Windows (PowerShell):
   ```bash
   .\venv\Scripts\Activate.ps1
   ```
   
   On Windows (CMD):
   ```bash
   venv\Scripts\activate.bat
   ```
   
   On macOS/Linux:
   ```bash
   source venv/bin/activate
   ```

4. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Initialize Database**
   ```bash
   python creat_db.py
   ```

6. **Run Database Migrations** (if needed)
   ```bash
   flask db upgrade
   ```

## Usage

### Starting the Application

1. **Activate Virtual Environment** (if not already activated)

2. **Run the Flask Application**
   ```bash
   python app.py
   ```

3. **Access the Web Application**
   - Open your browser and go to `http://localhost:5000`

### User Workflow

1. **Register/Login**
   - Create a new account or log in with existing credentials

2. **Make Predictions**
   - Navigate to the disease prediction section
   - Enter medical parameters or upload medical images
   - Click predict to get results

3. **View History**
   - Access prediction history from the dashboard
   - Download PDF reports

4. **Use Chatbot**
   - Chat with the AI assistant for health-related queries

### Admin Workflow

1. **Admin Login**
   - Access admin panel at `/admin` endpoint
   - Use admin credentials

2. **Manage Users**
   - View and manage registered users
   - Track user activity

3. **Monitor Predictions**
   - View system predictions and analytics

## Model Information

### Prediction Models

| Disease | Input Type | Model Type | Location |
|---------|-----------|-----------|----------|
| Diabetes | Medical Parameters | ML Classifier | Predictions/ |
| Heart Disease | Medical Parameters | ML Classifier | Predictions/ |
| Liver Disease | Medical Parameters | ML Classifier | Predictions/ |
| Lung Cancer | Medical Parameters | ML Classifier | Predictions/ |
| Breast Cancer (Mammo) | Image | Deep Learning (Keras) | static/models/ |
| Breast Cancer (Micro) | Image | Deep Learning (Keras) | static/models/ |
| Disease & Symptoms | Text/Symptoms | Classifier | Predictions/ |

### Model Files
- `mammo_bc.keras` - Mammographic breast cancer model
- `micro_bc.keras` - Microscopic breast cancer model
- `mammo_labels.json` - Mammography labels
- `my_index.faiss` - FAISS vector index for chatbot

## Configuration

### Key Settings (in app.py)
```python
app.secret_key = '9160b9fe81d61d458f9c107a2c61f3b66d10f5413e7d6f2cd30077daebed9783'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
```

### Google Generative AI Setup
- Configure your Google API key in the chatbot module
- Update in `chatbot.py` or `app.py`

## Database Models

### User Model
- id, username, email, password_hash, profile_pic, joined_date, last_active

### Admin Model
- id, username, email, password_hash

### Prediction Model
- id, user_id, disease_type, input_data, result, confidence, timestamp

### Feedback Model
- id, user_id, message, rating, timestamp

## API Endpoints

### User Routes
- `GET /` - Home page
- `POST /register` - User registration
- `POST /login` - User login
- `GET /logout` - User logout
- `GET /dashboard` - User dashboard
- `GET /history` - Prediction history
- `/diabetes`, `/heart`, `/liver`, `/lung_cancer`, `/breast_cancer` - Prediction pages

### Admin Routes
- `GET /admin` - Admin login
- `POST /admin/login` - Admin authentication
- `GET /admin/dashboard` - Admin dashboard
- `GET /admin/users` - User management

## Troubleshooting

### Common Issues

**Issue**: Module not found error
- **Solution**: Ensure virtual environment is activated and all dependencies are installed
  ```bash
  pip install -r requirements.txt
  ```

**Issue**: Database errors
- **Solution**: Reinitialize database
  ```bash
  python creat_db.py
  ```

**Issue**: Port already in use
- **Solution**: Change port in app.py or terminate process using the port

**Issue**: Image upload fails
- **Solution**: Ensure `uploads/` directory exists and has write permissions

## Development

### Training Models

To train or retrain models:

```bash
# For each disease type
python Predictions/diabetes_train_model.py
python Predictions/heart_train_model.py
python Predictions/liver_train_model.py
python Predictions/lungcancer_train_model.py
python Predictions/breastcancer_train_model.py
python Predictions/mammo_bc_train_model.py
```

### Preparing Chatbot Embeddings

```bash
python prepare_embeddings_fchatbot.py
```

## Security Considerations

- Change the secret key in production
- Use environment variables for sensitive data
- Enable HTTPS in production
- Implement rate limiting
- Validate all user inputs
- Keep dependencies updated

## Performance Optimization

- Image preprocessing is optimized for faster predictions
- FAISS indexes used for efficient chatbot searches
- Database queries are optimized with proper indexing
- CSS and JS are minified in production

## Future Enhancements

- Add more disease prediction models
- Implement real-time monitoring dashboards
- Add mobile app version
- Integrate with healthcare providers
- Implement advanced analytics
- Add multilingual support

## Support & Contact

For issues, suggestions, or contributions, please contact the development team or create an issue in the project repository.

## License

This project is for educational and healthcare purposes. Please ensure compliance with local healthcare regulations when deploying.

## Disclaimer

⚠️ **Medical Disclaimer**: This system is for informational purposes only and should not be used as a substitute for professional medical advice. Always consult with healthcare professionals for diagnosis and treatment.

---

**Last Updated**: May 2, 2026
