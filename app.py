from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load Model
try:
    model = joblib.load("sales_model.pkl")
    model_features = joblib.load("sales_features.pkl")
except:
    print("Error: Model files not found. Run sales_pipeline.py first.")

@app.route('/')
def home():
    return {
        "status": "online",
        "project": "E-commerce AI Insights API",
        "endpoints": {"predict_sale": "/predict (POST)"}
    }

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Format input for prediction
        input_df = pd.DataFrame([data])
        
        # Ensure all training features are present
        input_ready = input_df[model_features]
        
        # Predict
        prediction = model.predict(input_ready)[0]

        return jsonify({
            "predicted_transaction_value": round(float(prediction), 2),
            "currency": "USD",
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)