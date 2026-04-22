from flask import Flask, request, jsonify 
import joblib
import numpy as np

# initialise Flask app
app = Flask(__name__)  

# load models
model_dine = joblib.load("rf_dine_model.pkl")
model_take = joblib.load("rf_take_model.pkl")

@app.route('/predict', methods=['POST']) # define the endpoint for prediction
def predict():
    data = request.json 

    position = data.get('position')
    avg_service_time = data.get('avgServiceTime')
    party_size = data.get('partySize')
    queue_type = data.get('queueType')  # dine-in or takeaway

# validate input
    try:
        if queue_type == "dine-in": # if dine-in, include party size in features
            features = np.array([[position, avg_service_time, party_size]])
            prediction = model_dine.predict(features)[0]
        else:
            features = np.array([[position, avg_service_time]])
            prediction = model_take.predict(features)[0]

        return jsonify({
            "estimatedWaitTime": round(float(prediction)) # round prediction to nearest integer. return as JSON response
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__': # run flask app
    app.run()