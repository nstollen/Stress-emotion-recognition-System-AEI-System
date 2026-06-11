from flask import Flask, request, jsonify, render_template
from models.stress_model import predict_stress
from models.emotion_model import predict_emotion
from utils.interpreter import interpret

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    stress_result  = predict_stress(text)
    stress_label   = 1 if stress_result["label"] == "Stressed" else 0
    stress_score   = stress_result["confidence"] / 100

    emotion_result = predict_emotion(text)
    emotion_label  = emotion_result["label"]
    emotion_score  = emotion_result["confidence"] / 100
    top_emotions   = [(e["emotion"], e["score"] / 100) for e in emotion_result["top3"]]

    result = interpret(stress_label, stress_score, emotion_label, emotion_score, top_emotions, text)
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)