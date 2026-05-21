"""
College Helpdesk Chatbot - Flask App
Deep Learning Project
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import json
import random
import nltk
from nltk.stem import LancasterStemmer
from tensorflow.keras.models import load_model

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)
stemmer = LancasterStemmer()

# Load trained model and data
print("Loading model...")
model = load_model("chatbot_model.h5")

with open("words.pkl", "rb") as f:
    words = pickle.load(f)

with open("data.pkl", "rb") as f:
    data = pickle.load(f)

print("✅ Model loaded successfully!")


def bag_of_words(user_input):
    tokens = nltk.word_tokenize(user_input.lower())
    stemmed = [stemmer.stem(w) for w in tokens if w.isalpha()]
    bag = [1 if w in stemmed else 0 for w in words]
    return np.array(bag)


def get_response(user_input):
    bow = bag_of_words(user_input)
    prediction = model.predict(np.array([bow]), verbose=0)[0]

    confidence = np.max(prediction)
    best_index = np.argmax(prediction)

    # If confidence too low, return default message
    if confidence < 0.3:
        return "Sorry, I did not understand your question. Please try asking differently or contact the college office at +91-22-12345678."

    return data[best_index]["answer"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "").strip()
    if not user_msg:
        return jsonify({"reply": "Please type a message!"})

    reply = get_response(user_msg)
    return jsonify({"reply": reply})


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  🎓 ABC College Helpdesk Chatbot")
    print("  Deep Learning Project")
    print("="*45)
    print("  👉 Open: http://localhost:5000")
    print("="*45 + "\n")
    app.run(debug=True, port=5000)
