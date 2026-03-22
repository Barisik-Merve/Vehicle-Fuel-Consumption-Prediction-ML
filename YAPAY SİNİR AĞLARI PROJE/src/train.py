import pandas as pd
import numpy as np
from data_loader import load_data
from preprocessing import preprocess_data
from model import create_model
import pickle
import os
from sklearn.metrics import mean_squared_error, r2_score

def train():
    # Load and preprocess
    print("Veri yükleniyor...")
    df = load_data()
    print("Veri işleniyor (MPG ve Fiyat)...")
    # Multi-output target
    X_train, X_test, y_train, y_test = preprocess_data(df, target_column=['mpg', 'price'])
    
    # Create model
    print("YSA Modeli oluşturuluyor (Multi-Output MLP)...")
    model = create_model()
    
    # Train
    print("Eğitim başlıyor...")
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Test Sonuçları:")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model 'models/model.pkl' olarak kaydedildi.")

    # Save metrics
    import json
    metrics = {
        'mse': round(mse, 4),
        'r2': round(r2, 4),
        'input_shape': X_train.shape[1],
        'model_type': 'MLPRegressor Multi-Output'
    }
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f)
    print("Metrikler 'models/metrics.json' olarak kaydedildi.")

if __name__ == "__main__":
    train()
