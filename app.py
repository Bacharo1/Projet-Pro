from flask import Flask, request, render_template
import mysql.connector
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Connexion à MySQL
def connect_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="12345678910Popo",
        database="classification_emails"
    )

# Charger les données depuis MySQL
def load_data():
    conn = connect_db()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT sujet, corps, categorie_predite FROM emails")
    rows = cursor.fetchall()
    conn.close()
    return pd.DataFrame(rows)

# Entraînement du modèle
def train_model():
    df = load_data()
    df["texte"] = df["sujet"] + " " + df["corps"]

    # Stopwords français simples
    stopwords_fr = [
        "le", "la", "les", "un", "une", "des", "de", "du", "et",
        "en", "à", "dans", "que", "qui", "pour", "sur", "par",
        "au", "aux"
    ]

    vectorizer = TfidfVectorizer(stop_words=stopwords_fr, max_features=1000)
    X = vectorizer.fit_transform(df["texte"])
    y = df["categorie_predite"]

    model = MultinomialNB()
    model.fit(X, y)

    return model, vectorizer

# Entraînement initial
model, vectorizer = train_model()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/analyser", methods=["POST"])
def analyser():
    email_text = request.form["email"]
    vect = vectorizer.transform([email_text])
    categorie = model.predict(vect)[0]
    return render_template("index.html", categorie=categorie)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
