# wheather-forcasting-project
🌦 Weather Prediction Web App
📌 Project Overview

This project is a Flask-based machine learning web application that predicts weather conditions using multiple classifiers.
The system allows users to train models, compare their performance, and make real-time predictions through an interactive web interface.

🚀 Features

✅ Train multiple ML models (Logistic Regression, Decision Tree, Random Forest, KNN)

✅ Compare model performance with accuracy charts & confusion matrices

✅ Save and load the best-trained model automatically

✅ Predict weather conditions based on user input (temperature, humidity, wind speed, etc.)

✅ User-friendly Flask web interface with visual plots

🛠 Tech Stack

Backend: Python (Flask)

Machine Learning: scikit-learn, NumPy, Pandas

Visualization: Matplotlib, Seaborn

Storage: Joblib (for saving models), CSV dataset

Frontend: HTML (Jinja templates), Bootstrap (optional styling)

📂 Project Structure
Weather-Prediction-App/
│
├── app.py                  # Main Flask app
├── utils/
│   └── preprocessing.py    # Data preprocessing functions
├── data/
│   └── weather_data.csv    # Dataset
├── models/
│   └── weather_models.pkl  # Saved trained model
├── static/
│   └── plots/              # Saved confusion matrices & accuracy plots
├── templates/
│   ├── index.html          # Home page
│   ├── compare.html        # Model comparison page
│   └── predict.html        # Prediction page
└── README.md               # Project documentation

⚙️ Installation & Setup

Clone the repository:

git clone https://github.com/your-username/weather-prediction-app.git
cd weather-prediction-app


Create & activate virtual environment:

python -m venv venv
venv\Scripts\activate    # For Windows
source venv/bin/activate # For Linux/Mac


Install dependencies:

pip install -r requirements.txt


Run the Flask app:

python app.py


Open in browser:

http://127.0.0.1:5000/

📊 Usage Workflow

Train Models → Upload dataset & train ML models.

Compare Models → View accuracy comparison & confusion matrices.

Predict Weather → Enter features (temperature, humidity, wind, etc.) to get prediction.



👩‍💻 Author
samra naz 


Developed by [Your Name] ✨
Feel free to contribute or suggest improvements!
