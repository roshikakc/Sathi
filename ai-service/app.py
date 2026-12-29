import os

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

from preprocess import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

MIN_WORDS = 20            # shorter texts are often wrongly predicted as Normal
MAX_CHARS = 5000
RISK_THRESHOLD = 0.30     # flag as high risk if P(Suicidal) is at least this value

DESCRIPTIONS = {
    'Normal': 'No significant mental health concern was detected in this text.',
    'Depression': 'Persistent low mood, loss of interest, or feelings of hopelessness.',
    'Anxiety': 'Excessive worry, fear, or panic that interferes with daily life.',
    'Stress': 'Feeling overwhelmed or under heavy pressure.',
    'Bipolar': 'Marked swings between very high and very low moods.',
    'Suicidal': 'Language related to hopelessness or thoughts of self-harm.',
    'Personality disorder': 'Long-standing patterns of unstable emotions, relationships, or self-image.',
}

# Load the files saved by train.py, once, when the server starts
vectorizer = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
model = joblib.load(os.path.join(MODEL_DIR, 'model.pkl'))
label_names = joblib.load(os.path.join(MODEL_DIR, 'label_names.pkl'))

app = Flask(__name__)
CORS(app)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not data or 'text' not in data:
        return jsonify({'error': 'Send JSON with a "text" field'}), 400

    text = data['text']
    if not isinstance(text, str):
        return jsonify({'error': 'The text must be a string'}), 400
    if len(text) > MAX_CHARS:
        return jsonify({'error': f'The text must be under {MAX_CHARS} characters'}), 400
    if len(text.split()) < MIN_WORDS:
        return jsonify({'error': f'Please write at least {MIN_WORDS} words so the result is more reliable'}), 400

    cleaned = preprocess_text(text)                  # same cleaning as in training
    if not cleaned.strip():
        return jsonify({'error': 'The text has no usable words'}), 400

    vector = vectorizer.transform([cleaned])         # same vocabulary as in training
    probabilities = model.predict_proba(vector)[0]

    best = int(probabilities.argmax())
    category = label_names[int(model.classes_[best])]
    confidence = float(probabilities[best])

    all_scores = {label_names[int(c)]: round(float(p), 4)
                  for c, p in zip(model.classes_, probabilities)}

    return jsonify({
        'category': category,
        'description': DESCRIPTIONS[category],
        'confidence': round(confidence, 4),
        'probabilities': all_scores,
        'recommendedSpecialization': 'General Consultation' if category == 'Normal' else category,
        'highRisk': all_scores['Suicidal'] >= RISK_THRESHOLD,
    })


if __name__ == '__main__':
    # 127.0.0.1 = only this computer can reach it (the service is private)
    app.run(host='127.0.0.1', port=5001, debug=True)
    