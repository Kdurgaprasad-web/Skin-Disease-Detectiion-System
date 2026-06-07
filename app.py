import os
import time
import sqlite3
import numpy as np
import cv2
from datetime import datetime
from flask import Flask, render_template, request, redirect, session
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# LOAD MODEL
model = load_model("skin_disease_model.h5")

# ⚠️ IMPORTANT: adjust if needed
class_names = ['acne', 'eczema', 'fungal', 'psoriasis', 'normal']


# ---------- DATABASE ---------- #
def init_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            password TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            image TEXT,
            result TEXT,
            confidence TEXT,
            date TEXT
        )
    """)

    conn.commit()
    conn.close()

init_db()


# ---------- IMAGE QUALITY ---------- #
def check_quality(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur < 50:
        return "Low"
    elif blur < 150:
        return "Moderate"
    else:
        return "Good"


# ---------- PREPROCESS ---------- #
def preprocess(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img


# ---------- ROUTES ---------- #

@app.route('/')
def home():
    return redirect('/login')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']

        conn = sqlite3.connect("database.db")
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username=? AND password=?", (u, p))
        user = cur.fetchone()
        conn.close()

        if user:
            session['user'] = u
            return redirect('/dashboard')
        else:
            return "Invalid Credentials"

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']

        conn = sqlite3.connect("database.db")
        cur = conn.cursor()
        cur.execute("INSERT INTO users (username, password) VALUES (?, ?)", (u, p))
        conn.commit()
        conn.close()

        return redirect('/login')

    return render_template('register.html')


@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():

    if 'user' not in session:
        return redirect('/login')

    if request.method == 'POST':

        if 'start' in request.form:
            return render_template('index.html', user=session['user'], show_form=True)

        file = request.files.get('file')

        if not file or file.filename == '':
            return render_template('index.html',
                                   user=session['user'],
                                   show_form=True,
                                   result="No file selected")

        filename = str(int(time.time())) + "_" + file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            pil_img = Image.open(filepath).convert("RGB")
            img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except:
            return render_template('index.html',
                                   user=session['user'],
                                   show_form=True,
                                   result="Invalid image")

        quality = check_quality(img_cv)

        # ---------- MODEL ---------- #
        processed = preprocess(img_cv)
        preds = model.predict(processed)[0]

        print("Predictions:", preds)

        index = np.argmax(preds)

        # Safety check
        if index >= len(class_names):
            return render_template('index.html',
                                   user=session['user'],
                                   show_form=True,
                                   result="Model class mismatch",
                                   confidence="0%",
                                   risk="Error",
                                   quality=quality,
                                   img_path=filepath)

        predicted_class = class_names[index]
        conf = float(np.max(preds)) * 100

        # ---------- UPDATED LOGIC (FIXED 🔥) ---------- #
        if predicted_class.lower() == "normal":
            result = "Skin appears healthy"
            risk = "Low"

        elif conf > 80:
            result = predicted_class.capitalize()
            risk = "High"

        elif conf > 55:   # 🔥 changed from 70 → 55
            result = "Possible " + predicted_class.capitalize()
            risk = "Medium"

        else:
            result = "Uncertain - Try clear image"
            risk = "Low"

        confidence = f"{conf:.2f}%"

        # ---------- SAVE ---------- #
        conn = sqlite3.connect("database.db")
        cur = conn.cursor()

        cur.execute("INSERT INTO history VALUES (NULL, ?, ?, ?, ?, ?)",
                    (session['user'], filename, result, confidence, datetime.now()))

        conn.commit()
        conn.close()

        return render_template('index.html',
                               user=session['user'],
                               show_form=True,
                               result=result,
                               confidence=confidence,
                               risk=risk,
                               quality=quality,
                               img_path=filepath)

    return render_template('index.html',
                           user=session['user'],
                           show_form=False)


@app.route('/history')
def history():
    conn = sqlite3.connect("database.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM history WHERE username=?", (session['user'],))
    data = cur.fetchall()
    conn.close()

    return render_template('history.html', data=data)


@app.route('/delete/<int:id>')
def delete(id):
    conn = sqlite3.connect("database.db")
    cur = conn.cursor()
    cur.execute("DELETE FROM history WHERE id=?", (id,))
    conn.commit()
    conn.close()
    return redirect('/history')


@app.route('/clear_all')
def clear_all():
    conn = sqlite3.connect("database.db")
    cur = conn.cursor()
    cur.execute("DELETE FROM history")
    conn.commit()
    conn.close()
    return redirect('/history')


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/login')


if __name__ == "__main__":
    app.run(debug=True)