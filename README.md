# 🎓 ABC College Helpdesk Chatbot
### Deep Learning Project | Python + Flask + Neural Network

---

## 📁 Files
```
college_chatbot/
├── dataset.json       ← 100+ Q&A dataset (khud banaya)
├── train.py           ← Model training script
├── app.py             ← Flask web server
├── requirements.txt   ← Libraries
└── templates/
    └── index.html     ← Chatbot UI
```

---

## ▶️ Steps to Run

### Step 1 — Install libraries
```
pip install -r requirements.txt
```

### Step 2 — Train the model
```
python train.py
```
(Ek baar hi karna hai — 2-3 min lagenge)

### Step 3 — Start server
```
python app.py
```

### Step 4 — Open browser
```
http://localhost:5000
```

---

## 🧠 How it works
1. Dataset JSON mein Q&A pairs hain
2. train.py Neural Network train karta hai
3. Model user ka question samajhta hai
4. Best matching answer deta hai

## 🛠️ Tech Stack
- Python, Flask, TensorFlow/Keras, NLTK, NumPy
- No API key needed!
