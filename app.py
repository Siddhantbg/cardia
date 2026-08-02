from flask import Flask, request, jsonify
from flask_cors import CORS
import onnxruntime as rt
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load the ONNX model
sess = rt.InferenceSession("best_model.onnx")

# Get feature names and types from the model
FEATURE_NAMES = [inp.name for inp in sess.get_inputs()]
FEATURE_TYPES = {inp.name: inp.type for inp in sess.get_inputs()}

@app.route('/')
def home():
    return jsonify({
        'message': 'Heart Disease Prediction API',
        'endpoints': {
            '/predict': 'POST - Make a prediction',
            '/health': 'GET - Check API health',
            '/features': 'GET - Get expected features'
        }
    })

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': True})

@app.route('/features')
def features():
    return jsonify({
        'features': FEATURE_NAMES,
        'count': len(FEATURE_NAMES)
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert input to DataFrame
        if isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame([data])
        
        # Ensure all features are present
        missing_features = set(FEATURE_NAMES) - set(df.columns)
        if missing_features:
            return jsonify({
                'error': f'Missing features: {list(missing_features)}'
            }), 400
        
        # Reorder columns to match training
        df = df[FEATURE_NAMES]
        
        # Prepare input dictionary for ONNX with correct types
        input_dict = {}
        for feature in FEATURE_NAMES:
            # Determine the correct dtype based on model expectations
            if 'int64' in FEATURE_TYPES[feature]:
                dtype = np.int64
            else:
                dtype = np.float32
            input_dict[feature] = df[[feature]].values.astype(dtype)
        
        # Make prediction
        pred_onx = sess.run(None, input_dict)
        probabilities = pred_onx[1]  # Get probabilities
        predictions = pred_onx[0]    # Get class predictions
        
        # Format response
        results = []
        for i in range(len(df)):
            results.append({
                'prediction': int(predictions[i]),
                'probability_no_disease': float(probabilities[i][0]),
                'probability_disease': float(probabilities[i][1]),
                'risk_level': 'High' if probabilities[i][1] > 0.7 else 'Medium' if probabilities[i][1] > 0.4 else 'Low'
            })
        
        if len(results) == 1:
            return jsonify(results[0])
        else:
            return jsonify({'predictions': results})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Heart Disease Prediction API...")
    print("Model loaded successfully!")
    print("\nAvailable endpoints:")
    print("  - GET  http://localhost:8000/")
    print("  - GET  http://localhost:8000/health")
    print("  - GET  http://localhost:8000/features")
    print("  - POST http://localhost:8000/predict")
    print("\nExample request:")
    print('  curl -X POST http://localhost:8000/predict \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"State": 1, "Sex": 0, "GeneralHealth": 3, ...}\'')
    print()
    app.run(debug=True, host='0.0.0.0', port=8000)
