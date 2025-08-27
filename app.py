from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
import joblib
from utils.preprocessing import load_and_preprocess

app = Flask(__name__)
app.secret_key = "weather_secret_key"

# Paths
DATA_PATH = "data/weather_data.csv"
MODEL_PATH = "models/weather_models.pkl"
PLOTS_PATH = "static/plots/"

# Ensure directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

# Global variable
metrics_summary = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train_model():
    global metrics_summary

    if os.path.exists(MODEL_PATH):
        flash("Model already trained! Skip retraining for faster performance.", "info")
        return redirect(url_for('index'))

    # Load and preprocess data
    X_train, X_test, y_train, y_test, le, scaler, df = load_and_preprocess(DATA_PATH)

    models_dict = {
        'Logistic Regression': LogisticRegression(max_iter=500),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(),
        'K-Nearest Neighbors': KNeighborsClassifier()
    }

    metrics_summary = {}

    for name, model in models_dict.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        metrics_summary[name] = acc

        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"{PLOTS_PATH}{name.replace(' ', '_')}_cm.png")
        plt.close()

    best_model_name = max(metrics_summary, key=metrics_summary.get)
    best_model = models_dict[best_model_name]
    joblib.dump({'model': best_model, 'le': le, 'scaler': scaler, 'metrics': metrics_summary}, MODEL_PATH)

    flash(f"Training Completed! Best Model: {best_model_name} with Accuracy: {metrics_summary[best_model_name]:.2f}", "success")
    return redirect(url_for('index'))

@app.route('/compare')
def compare_models():
    global metrics_summary

    if not metrics_summary and os.path.exists(MODEL_PATH):
        data = joblib.load(MODEL_PATH)
        metrics_summary = data.get("metrics", {})

    if metrics_summary:
        plt.figure(figsize=(7, 5))
        plt.bar(metrics_summary.keys(), metrics_summary.values(), color=['blue', 'green', 'orange', 'red'])
        plt.title("Model Accuracy Comparison")
        plt.ylabel("Accuracy")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(f"{PLOTS_PATH}accuracy_comparison.png")
        plt.close()

    plot_files = [f for f in os.listdir(PLOTS_PATH) if f.endswith(".png")]
    return render_template('compare.html', plot_files=plot_files)

@app.route('/predict', methods=['GET', 'POST'])
def predict_weather():
    if request.method == 'POST':
        if not os.path.exists(MODEL_PATH):
            flash("Please train the model first!", "warning")
            return redirect(url_for('index'))

        data = joblib.load(MODEL_PATH)
        model = data['model']
        le = data['le']        # Label encoder for Precip Type
        scaler = data['scaler']

        # Get input from form
        temp = float(request.form.get('temp', 0))
        app_temp = float(request.form.get('app_temp', 0))
        humidity = float(request.form.get('humidity', 0))
        wind_speed = float(request.form.get('wind_speed', 0))
        wind_bearing = float(request.form.get('wind_bearing', 0))
        visibility = float(request.form.get('visibility', 0))
        cloud = float(request.form.get('cloud', 0))
        pressure = float(request.form.get('pressure', 0))
        precip_type = request.form.get('precip_type', 'none')

        # Encode Precip Type
        try:
            precip_encoded = le.transform([precip_type])[0]
        except:
            precip_encoded = 0  # Default if unknown type

        # Arrange features in same order as training
        features = np.array([[temp, app_temp, humidity, wind_speed,
                              wind_bearing, visibility, cloud, pressure, precip_encoded]])

        # Scale features
        features_scaled = scaler.transform(features)

        # Prediction
        pred_class = model.predict(features_scaled)[0]
        weather_pred = le.inverse_transform([pred_class])[0] if hasattr(le, "inverse_transform") else pred_class

        return render_template('predict.html', prediction=weather_pred)

    return render_template('predict.html', prediction=None)

if __name__ == "__main__":
    app.run(debug=False)
