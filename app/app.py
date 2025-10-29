from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model
model_path = os.path.join(os.path.dirname(__file__), "../models/student_score_model.pkl")
model = joblib.load(model_path)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        hours = float(request.form["hours"])
        prediction = model.predict(np.array([[hours]]))[0]
        return render_template("index.html", prediction_text=f"Predicted Score: {round(prediction, 2)}%")
    except:
        return render_template("index.html", prediction_text="⚠️ Please enter a valid number")

if __name__ == "__main__":
    app.run(debug=True)