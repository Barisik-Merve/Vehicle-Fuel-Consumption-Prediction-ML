import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

def preprocess_data(df, target_column='mpg', test_size=0.2, random_state=42):
    # Select features
    features = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model_year', 'origin']
    
    X = df[features]
    y = df[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)
    
    # Scale Y (Critical for MPG vs Price balance)
    scaler_y = StandardScaler()
    # Reshape if 1D array
    if len(y_train.shape) == 1:
        y_train_reshaped = y_train.values.reshape(-1, 1)
        y_test_reshaped = y_test.values.reshape(-1, 1)
    else:
        y_train_reshaped = y_train
        y_test_reshaped = y_test
        
    y_train_scaled = scaler_y.fit_transform(y_train_reshaped)
    y_test_scaled = scaler_y.transform(y_test_reshaped)
    
    # Save scalers for later use
    os.makedirs('models', exist_ok=True)
    with open('models/scaler_x.pkl', 'wb') as f:
        pickle.dump(scaler_x, f)
        
    with open('models/scaler_y.pkl', 'wb') as f:
        pickle.dump(scaler_y, f)
        
    return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled

if __name__ == "__main__":
    from data_loader import load_data
    try:
        df = load_data()
        X_train, X_test, y_train, y_test = preprocess_data(df)
        print("Data preprocessed and scaler saved.")
    except Exception as e:
        print(f"Error: {e}")
