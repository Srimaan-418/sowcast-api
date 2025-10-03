# app.py
import pickle
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load BOTH models
with open('temp_model.pkl', 'rb') as file:
    temp_model = pickle.load(file)

with open('rain_model.pkl', 'rb') as file:
    rain_model = pickle.load(file)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    input_data = pd.DataFrame([data])
    
    # Make a prediction with EACH model
    temp_prediction = temp_model.predict(input_data)
    rain_prediction = rain_model.predict(input_data)
    
    # Return a combined result
    return jsonify({
        'predicted_max_temp': temp_prediction[0],
        'predicted_rain': int(rain_prediction[0]) # 1 for rain, 0 for no rain
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)