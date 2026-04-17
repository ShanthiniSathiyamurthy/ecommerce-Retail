import pandas as pd
import joblib
import os
import time
from flask import Flask, render_template_string
import subprocess

app = Flask(__name__)

# Paths
MODEL_PATH = "sales_model.pkl"
DATA_PATH = "cleaned_sales_data.csv"
PIPELINE_SCRIPT = "sales_pipeline.py"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Sales AI Monitor</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f4f7f6; padding: 50px; }
        .card { border: none; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.08); }
        .header { background-color: #2c3e50; color: white; padding: 30px; border-radius: 15px 15px 0 0; }
        .btn-sync { background-color: #1abc9c; color: white; border: none; }
        .btn-sync:hover { background-color: #16a085; color: white; }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-md-10">
                <div class="card">
                    <div class="header text-center">
                        <h2>📊 E-commerce Sales AI Monitor</h2>
                    </div>
                    <div class="card-body p-5">
                        <div class="row mb-4">
                            <div class="col-md-4 text-center">
                                <h6 class="text-muted">Database Records</h6>
                                <h4>{{ row_count }}</h4>
                            </div>
                            <div class="col-md-4 text-center border-start border-end">
                                <h6 class="text-muted">Model Status</h6>
                                <h4 class="text-success">Active</h4>
                            </div>
                            <div class="col-md-4 text-center">
                                <h6 class="text-muted">Last Training</h6>
                                <h4>{{ last_trained }}</h4>
                            </div>
                        </div>

                        <div class="alert alert-info">
                            <strong>System Note:</strong> The Gradient Boosting model is trained to predict individual transaction values based on time-series features and unit pricing.
                        </div>

                        <div class="text-center mt-4">
                            <a href="/retrain" class="btn btn-sync btn-lg px-5">Refresh Live Sales Data</a>
                        </div>

                        {% if message %}
                        <div class="alert alert-warning mt-4 text-center">
                            {{ message }}
                        </div>
                        {% endif %}
                    </div>
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""

def get_stats():
    stats = {
        "last_trained": time.ctime(os.path.getmtime(MODEL_PATH)) if os.path.exists(MODEL_PATH) else "Never",
        "row_count": 0,
        "message": None
    }
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        stats["row_count"] = len(df)
    return stats

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, **get_stats())

@app.route('/retrain')
def retrain():
    try:
        process = subprocess.run(["python", PIPELINE_SCRIPT], capture_output=True, text=True)
        msg = "Success: Sales data updated and model retrained!" if process.returncode == 0 else f"Error: {process.stderr}"
    except Exception as e:
        msg = f"Exception: {str(e)}"
    
    stats = get_stats()
    stats["message"] = msg
    return render_template_string(HTML_TEMPLATE, **stats)

if __name__ == "__main__":
    app.run(port=5001, debug=True)