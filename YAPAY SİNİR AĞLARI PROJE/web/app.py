import json
from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load model and scaler
model = None
scaler_x = None
scaler_y = None
scaler_y = None
metrics = {}

def load_artifacts():
    global model, scaler_x, scaler_y
    try:
        base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        model_path = os.path.join(base_path, 'models', 'model.pkl')
        scaler_x_path = os.path.join(base_path, 'models', 'scaler_x.pkl')
        scaler_y_path = os.path.join(base_path, 'models', 'scaler_y.pkl')
        
        if os.path.exists(model_path) and os.path.exists(scaler_x_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(scaler_x_path, 'rb') as f:
                scaler_x = pickle.load(f)
            # Load Y scaler if exists (for price/mpg inverse transform)
            if os.path.exists(scaler_y_path):
                with open(scaler_y_path, 'rb') as f:
                    scaler_y = pickle.load(f)
            
            print("Model ve Scaler'lar başarıyla yüklendi.")
            
            # Metrics loading remains the same
            metrics_path = os.path.join(base_path, 'models', 'metrics.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)
        else:
            print("Model dosyaları bulunamadı. Lütfen önce training yapın.")
    except Exception as e:
        print(f"Artifact yükleme hatası: {e}")

@app.route('/')
def home():
    return render_template('index.html', metrics=metrics)

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler_x, scaler_y
    if not model or not scaler_x:
        load_artifacts()
        if not model:
            return jsonify({'error': 'Model hazır değil'}), 500

    try:
        # Features: cylinders, displacement, horsepower, weight, acceleration, model_year, origin
        data = request.form
        features = [
            float(data.get('cylinders')),
            float(data.get('displacement')),
            float(data.get('horsepower')),
            float(data.get('weight')),
            float(data.get('acceleration')),
            float(data.get('model_year')),
            float(data.get('origin'))
        ]
        
        features_array = np.array([features])
        scaled_features = scaler_x.transform(features_array)
        
        # Predict (Returns [mpg_scaled, price_scaled])
        prediction_scaled = model.predict(scaled_features)
        
        # Inverse transform
        if scaler_y:
            prediction = scaler_y.inverse_transform(prediction_scaled.reshape(1, -1))
            mpg_result = prediction[0][0]
            price_result = prediction[0][1]
        else:
            # Fallback if no y scaler (shouldn't happen with new train)
            mpg_result = prediction_scaled[0][0] # Assuming first output is MPG
            price_result = 0 # No price prediction without scaler_y
        
        # Convert MPG to L/100km (Approximate conversion: 235.215 / mpg)
        l_100km = 235.215 / mpg_result if mpg_result > 0 else 0
        
        return jsonify({
            'mpg': round(mpg_result, 1),
            'l_100km': round(l_100km, 1),
            'price': round(price_result, 0),
            'suggestion': get_suggestion(l_100km)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

def get_suggestion(l_100km):
    # Efficiency based
    if l_100km < 6.0:
        return "🌟 Mükemmel Verimlilik: Aracınız modern hibrit standartlarında yakıt tüketiyor."
    elif l_100km < 9.0:
        return "✅ İyi Seviye: Günlük kullanım için ideal, ekonomik bir araç."
    elif l_100km < 12.0:
        return "⚠️ Ortalama Üstü: Agresif sürüşten kaçınarak %15'e kadar tasarruf sağlayabilirsiniz."
    else:
        return "🛑 Yüksek Tüketim: Gereksiz yükleri boşaltın ve lastik basınçlarını haftalık kontrol edin."

if __name__ == '__main__':
    load_artifacts()
    app.run(debug=True, port=5000)
