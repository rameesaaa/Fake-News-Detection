from flask import Flask, render_template, request
import os
import json
import joblib
import re
import string


app = Flask(__name__)


# ============================================================
# MODEL FILE PATHS
# ============================================================

MODEL_DIR = "model"

VECTORIZER_PATH = os.path.join(
    MODEL_DIR,
    "tfidf_vectorizer.pkl"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model.pkl"
)

META_PATH = os.path.join(
    MODEL_DIR,
    "meta.pkl"
)

RESULTS_PATH = os.path.join(
    MODEL_DIR,
    "results.json"
)


# ============================================================
# TEXT CLEANING
# IMPORTANT:
# This should match train_model.py
# ============================================================

def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove HTML tags
    text = re.sub(
        r"<.*?>",
        "",
        text
    )

    # Remove punctuation
    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    # Remove numbers
    text = re.sub(
        r"\d+",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# LOAD MODEL
# ============================================================

vectorizer = None
model = None
meta = {}
results = {}


try:

    # Load TF-IDF vectorizer
    vectorizer = joblib.load(
        VECTORIZER_PATH
    )

    # Load trained model
    model = joblib.load(
        MODEL_PATH
    )

    # Load model information
    if os.path.exists(META_PATH):

        meta = joblib.load(
            META_PATH
        )

    # Load model results
    if os.path.exists(RESULTS_PATH):

        with open(
            RESULTS_PATH,
            "r"
        ) as file:

            results = json.load(file)

    print()
    print("========================================")
    print("       MODEL LOADED SUCCESSFULLY")
    print("========================================")

    print("Vectorizer :", type(vectorizer).__name__)
    print("Model      :", type(model).__name__)

    if meta:

        print(
            "Best Model :",
            meta.get("best_model")
        )

        print(
            "Best Accuracy :",
            meta.get("best_accuracy")
        )

    if hasattr(model, "classes_"):

        print(
            "Model Classes :",
            model.classes_
        )

    print("========================================")
    print()


except Exception as e:

    print()
    print("========================================")
    print("          MODEL LOADING ERROR")
    print("========================================")
    print(e)
    print("========================================")
    print()

    vectorizer = None
    model = None


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_news(news_text):

    # --------------------------------------------------------
    # Clean text
    # --------------------------------------------------------

    cleaned_text = clean_text(
        news_text
    )

    if not cleaned_text:

        return None, None, cleaned_text

    # --------------------------------------------------------
    # Convert text to TF-IDF
    # --------------------------------------------------------

    features = vectorizer.transform(
        [cleaned_text]
    )

    # --------------------------------------------------------
    # Make prediction
    # --------------------------------------------------------

    prediction_value = model.predict(
        features
    )[0]

    # Convert prediction to integer
    try:

        prediction_value = int(
            prediction_value
        )

    except Exception:

        pass

    # --------------------------------------------------------
    # IMPORTANT LABEL MAPPING
    #
    # Fake = 0
    # Real = 1
    # --------------------------------------------------------

    if prediction_value == 1:

        prediction = "REAL NEWS"

    else:

        prediction = "FAKE NEWS"

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = None

    # --------------------------------------------------------
    # Models having predict_proba()
    # --------------------------------------------------------

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = model.predict_proba(
            features
        )[0]

        confidence = (
            max(probabilities) * 100
        )

    # --------------------------------------------------------
    # Passive Aggressive Classifier
    # --------------------------------------------------------

    elif hasattr(
        model,
        "decision_function"
    ):

        decision = model.decision_function(
            features
        )[0]

        # Convert decision score into
        # a simple confidence-like value
        confidence = (
            1 /
            (
                1 +
                pow(
                    2.71828,
                    -abs(decision)
                )
            )
        ) * 100

    # --------------------------------------------------------
    # DEBUG INFORMATION
    # --------------------------------------------------------

    print()
    print("----------------------------------------")
    print("NEWS PREDICTION")
    print("----------------------------------------")

    print(
        "Original text:",
        news_text[:200]
    )

    print(
        "Cleaned text:",
        cleaned_text[:200]
    )

    print(
        "Prediction value:",
        prediction_value
    )

    print(
        "Prediction:",
        prediction
    )

    if confidence is not None:

        print(
            "Confidence:",
            round(confidence, 2),
            "%"
        )

    # Show model classes
    if hasattr(
        model,
        "classes_"
    ):

        print(
            "Model classes:",
            model.classes_
        )

    # Show decision score
    if hasattr(
        model,
        "decision_function"
    ):

        try:

            decision_score = (
                model.decision_function(
                    features
                )[0]
            )

            print(
                "Decision score:",
                decision_score
            )

        except Exception:
            pass

    # Show probabilities
    if hasattr(
        model,
        "predict_proba"
    ):

        try:

            probabilities = (
                model.predict_proba(
                    features
                )[0]
            )

            print(
                "Probabilities:",
                probabilities
            )

        except Exception:
            pass

    print("----------------------------------------")
    print()

    return (
        prediction,
        confidence,
        cleaned_text
    )


# ============================================================
# HOME PAGE
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    prediction = None

    confidence = None

    error = None

    news_text = ""

    # --------------------------------------------------------
    # POST REQUEST
    # --------------------------------------------------------

    if request.method == "POST":

        news_text = request.form.get(
            "news_text",
            ""
        ).strip()

        # ----------------------------------------------------
        # Check empty input
        # ----------------------------------------------------

        if not news_text:

            error = (
                "Please enter some news text."
            )

        # ----------------------------------------------------
        # Check model
        # ----------------------------------------------------

        elif (
            model is None
            or vectorizer is None
        ):

            error = (
                "Trained model not found. "
                "Please train the model first."
            )

        # ----------------------------------------------------
        # Make prediction
        # ----------------------------------------------------

        else:

            try:

                (
                    prediction,
                    confidence,
                    cleaned_text
                ) = predict_news(
                    news_text
                )

            except Exception as e:

                error = (
                    "Prediction error: "
                    + str(e)
                )

                print()
                print(
                    "Prediction error:",
                    e
                )
                print()

    # --------------------------------------------------------
    # Send data to HTML
    # --------------------------------------------------------

    return render_template(

        "index.html",

        prediction=prediction,

        confidence=confidence,

        error=error,

        results=results,

        meta=meta,

        news_text=news_text
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route(
    "/health"
)
def health():

    if (
        model is not None
        and vectorizer is not None
    ):

        return {
            "status": "OK",
            "model_loaded": True,
            "model": type(model).__name__,
            "vectorizer": type(vectorizer).__name__
        }

    return {
        "status": "ERROR",
        "model_loaded": False
    }


# ============================================================
# RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("      FAKE NEWS DETECTION SYSTEM")
    print("========================================")
    print("Starting Flask application...")
    print("Open: http://127.0.0.1:5000")
    print("========================================")
    print()

    app.run(
        debug=True
    )