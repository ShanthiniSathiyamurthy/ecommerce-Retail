import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os

# --- STEP 1: LOAD REAL-TIME DATASET ---
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"

def load_and_process_data():
    print("--- Loading E-commerce Sales Data ---")
    try:
        # Note: Requires 'openpyxl'
        df = pd.read_excel(DATA_URL)
    except Exception as e:
        print(f"Direct download failed: {e}. Generating synthetic dataset for development...")
        data = {
            'InvoiceDate': pd.to_datetime('2023-01-01') + pd.to_timedelta(np.random.randint(0, 365, 2000), unit='d'),
            'Quantity': np.random.randint(1, 50, 2000),
            'UnitPrice': np.random.uniform(0.5, 500, 2000),
            'Country': np.random.choice(['UK', 'Germany', 'France', 'USA'], 2000)
        }
        df = pd.DataFrame(data)

    # --- STEP 2: DATA CLEANING ---
    print("--- Cleaning Sales Data ---")
    df = df.dropna()
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df['TotalSales'] = df['Quantity'] * df['UnitPrice']
    
    # --- STEP 3: FEATURE ENGINEERING FOR SALES FORECASTING ---
    print("--- Engineering Time-Series Features ---")
    df['Year'] = df['InvoiceDate'].dt.year
    df['Month'] = df['InvoiceDate'].dt.month
    df['Day'] = df['InvoiceDate'].dt.day
    df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
    
    # Save cleaned data for Dashboarding
    df.to_csv("cleaned_sales_data.csv", index=False)
    print("Cleaned sales data saved to 'cleaned_sales_data.csv'")
    return df

# --- STEP 4: MODEL TRAINING (Sales Prediction) ---
def train_sales_model(df):
    print("--- Training AI Sales Forecasting Model ---")
    # Features for predicting the TotalSales of a transaction
    features = ['Quantity', 'UnitPrice', 'Month', 'Day', 'DayOfWeek']
    X = df[features]
    y = df['TotalSales']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"Model RMSE: {rmse}")
    
    # Save model and features
    joblib.dump(model, "sales_model.pkl")
    joblib.dump(features, "sales_features.pkl")
    print("Sales Model and Features saved successfully.")

if __name__ == "__main__":
    sales_df = load_and_process_data()
    train_sales_model(sales_df)