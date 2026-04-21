import numpy as np
import json, pickle, csv

from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from symptom_matcher import SymptomMatcher

app = Flask(__name__)
CORS(app)

# Load artifacts
model = load_model("artifacts/final_disease_model.keras")
with open('artifacts/symptom_matcher.pkl', 'rb') as f:
    matcher = pickle.load(f)
with open("artifacts/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)
with open("json/symptom_index.json", "r", encoding="utf-8") as f:
    symptom_index = json.load(f)

symptom_to_idx = {s: i for i, s in enumerate(symptom_index)}
input_dim = model.input_shape[1]  # same as len(symptom_index)
assert input_dim == len(symptom_index), "Model/input mapping size mismatch."

# Load Disease → Specialist mapping
def _load_specialist_mapping(path: str) -> dict:
    mapping = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                disease = (row.get("Disease") or "").strip()
                specialist = (row.get("Specialist") or "").strip()
                if disease and specialist:
                    mapping[disease.lower()] = specialist
    except Exception:
        mapping = {}
    return mapping

SPECIALIST_MAP = _load_specialist_mapping("csv/symptom_specialist.csv")
DEFAULT_SPECIALIST = "General Physician"

@app.get("/meta")
def meta():
    return jsonify({"input_dim": int(input_dim), "num_classes": int(model.output_shape[1])})

@app.post('/symptom-assessment')
def symptom_assessment():
    try:
        data = request.get_json()
        if not data or 'description' not in data:
            return jsonify({
                'error': 'Please provide "description" field in JSON body'
            }), 400

        description = data['description']
        symptoms = matcher.match(description)
        vec = np.zeros(len(symptom_index), dtype=np.float32)

        unknown = []
        for s in symptoms:
            idx = symptom_to_idx.get(s)
            if idx is not None:
                vec[idx] = 1.0
            else:
                unknown.append(s)

        probs = model.predict(vec.reshape(1, -1), verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        disease = label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(probs[pred_idx])
        specialist = SPECIALIST_MAP.get(disease.strip().lower(), DEFAULT_SPECIALIST)

        return jsonify({
            "symptoms": symptoms,
            "prediction": disease,
            "confidence": confidence,
            "unknown_symptoms": unknown,
            "specialist": specialist
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.post("/test-model")
def test_model():
    data = request.get_json(force=True)
    symptoms = data.get("symptoms", [])
    vec = np.zeros(len(symptom_index), dtype=np.float32)

    unknown = []
    for s in symptoms:
        idx = symptom_to_idx.get(s)
        if idx is not None:
            vec[idx] = 1.0
        else:
            unknown.append(s)

    probs = model.predict(vec.reshape(1, -1), verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    disease = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])
    specialist = SPECIALIST_MAP.get(disease.strip().lower(), DEFAULT_SPECIALIST)

    return jsonify({
        "prediction": disease,
        "confidence": confidence,
        "unknown_symptoms": unknown,
        "specialist": specialist
    })

if __name__ == "__main__":
    app.run(port=8080, debug=True)