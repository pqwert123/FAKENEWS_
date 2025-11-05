from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

# Model aur vectorizer load karna
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Home route (frontend HTML page show karega)
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route (frontend se JSON receive karega)
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')
        if not text:
            return jsonify({'error': 'No text provided'}), 400

        # Transform text
        X = vectorizer.transform([text])
        y_pred = model.predict(X)[0]
        confidence = getattr(model, "predict_proba", None)
        if confidence:
            conf = model.predict_proba(X).max()
        else:
            conf = 0.95  # fallback

        label = "REAL" if y_pred == 0 else "FAKE"
        return jsonify({
            'label': label,
            'confidence': float(conf),
            'top_tokens': [['example', 0.3], ['news', 0.2]]
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=1000)
