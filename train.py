"""
College Helpdesk Chatbot - Model Training
Deep Learning Project
Uses: NLTK + Neural Network (Keras/TensorFlow)
"""

import json
import numpy as np
import pickle
import random
import nltk
from nltk.stem import LancasterStemmer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD

# NLTK data download
nltk.download('punkt')
nltk.download('punkt_tab')

stemmer = LancasterStemmer()

# ── Load dataset ──────────────────────────────────────────
with open("dataset.json", "r") as f:
    data = json.load(f)

# ── Prepare training data ─────────────────────────────────
words = []
labels = []
docs = []

for i, item in enumerate(data):
    tokens = nltk.word_tokenize(item["question"].lower())
    words.extend(tokens)
    docs.append((tokens, i))
    labels.append(i)

# Stem and clean words
words = [stemmer.stem(w) for w in words if w.isalpha()]
words = sorted(set(words))
labels = list(range(len(data)))

print(f"✅ Total questions in dataset: {len(data)}")
print(f"✅ Unique words (vocabulary): {len(words)}")

# ── Create bag of words ───────────────────────────────────
training_X = []
training_Y = []

for doc_words, label_idx in docs:
    bag = []
    stemmed = [stemmer.stem(w.lower()) for w in doc_words]
    for w in words:
        bag.append(1 if w in stemmed else 0)

    output = [0] * len(labels)
    output[label_idx] = 1

    training_X.append(bag)
    training_Y.append(output)

training_X = np.array(training_X)
training_Y = np.array(training_Y)

print(f"✅ Training samples: {len(training_X)}")

# ── Build Neural Network ──────────────────────────────────
model = Sequential([
    Dense(128, input_shape=(len(words),), activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(labels), activation='softmax')
])

sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

print("\n🚀 Training model...")
model.fit(training_X, training_Y, epochs=200, batch_size=8, verbose=1)

# ── Save model and data ───────────────────────────────────
model.save("chatbot_model.h5")

with open("words.pkl", "wb") as f:
    pickle.dump(words, f)

with open("data.pkl", "wb") as f:
    pickle.dump(data, f)

print("\n✅ Model saved as chatbot_model.h5")
print("✅ Ready to run: python app.py")
