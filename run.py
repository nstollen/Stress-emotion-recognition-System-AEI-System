"""
run.py
------
Entry point for the packaged AEI exe.
This replaces app.py as the launch script so PyInstaller
can find all resources relative to the exe location.
"""
import sys
import os

# When running as a PyInstaller bundle, fix all relative paths
# so saved_models/, templates/, static/ are found correctly
if getattr(sys, 'frozen', False):
    # Running inside the .exe bundle
    BASE_DIR = sys._MEIPASS
    # Also set working directory to the folder containing the exe
    os.chdir(os.path.dirname(sys.executable))
else:
    # Running normally with python run.py
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    os.chdir(BASE_DIR)

from flask import Flask, request, jsonify, render_template
from models.stress_model import predict_stress
from models.emotion_model import predict_emotion
from utils.interpreter import interpret

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)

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
    import webbrowser
    print("=" * 50)
    print("  AEI Student Stress & Emotion Recognition")
    print("  Open your browser at: http://127.0.0.1:5000")
    print("  Press CTRL+C to stop the server")
    print("=" * 50)
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=False, port=5000)