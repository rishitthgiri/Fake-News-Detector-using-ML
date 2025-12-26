from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        text = request.form["news"]
        text_tfidf = vectorizer.transform([text])
        result = model.predict(text_tfidf)[0]
        prediction = "REAL NEWS" if result == 1 else "FAKE NEWS"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
