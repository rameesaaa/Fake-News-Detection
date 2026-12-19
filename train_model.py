import os
import re
import json
import string
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
DATASET_DIR = "dataset"

FAKE_CSV = os.path.join(DATASET_DIR, "Fake.csv")
TRUE_CSV = os.path.join(DATASET_DIR, "True.csv")

MODEL_DIR = "model"

RANDOM_STATE = 42
TEST_SIZE = 0.20
def clean_text(text):

    text = str(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

def load_data():

    if not os.path.exists(FAKE_CSV):
        raise FileNotFoundError(
            "Fake.csv not found inside the dataset folder."
        )

    if not os.path.exists(TRUE_CSV):
        raise FileNotFoundError(
            "True.csv not found inside the dataset folder."
        )

    print("\nLoading datasets...")

    fake_data = pd.read_csv(FAKE_CSV)
    true_data = pd.read_csv(TRUE_CSV)

    # Label Fake News as 0
    fake_data["label"] = 0

    # Label Real News as 1
    true_data["label"] = 1

    # Combine both datasets
    data = pd.concat(
        [fake_data, true_data],
        ignore_index=True
    )

    print("Fake news records :", len(fake_data))
    print("Real news records :", len(true_data))
    print("Total records     :", len(data))

    # Combine title and text
    data["title"] = data["title"].fillna("")
    data["text"] = data["text"].fillna("")

    data["content"] = (
        data["title"] + " " + data["text"]
    )

    return data
def preprocess_data(data):

    print("\nPreprocessing data...")

    # Remove duplicate news
    data = data.drop_duplicates(
        subset=["content"]
    )

    # Remove empty values
    data = data.dropna(
        subset=["content"]
    )

    # Clean the news text
    data["clean_content"] = data["content"].apply(
        clean_text
    )

    # Remove empty cleaned text
    data = data[
        data["clean_content"].str.strip() != ""
    ]

    print(
        "Records after preprocessing:",
        len(data)
    )

    return data

def train_models(X_train, X_test, y_train, y_test):

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),

        "Multinomial Naive Bayes":
            MultinomialNB(),

        "Passive Aggressive":
            PassiveAggressiveClassifier(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
    }

    results = {}

    best_model = None
    best_model_name = None
    best_accuracy = 0

    print("\n==============================")
    print("MODEL TRAINING")
    print("==============================")

    for name, model in models.items():

        print("\nTraining:", name)

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        predictions = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        results[name] = {

            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1 Score :", round(f1, 4))

        # Save confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Fake", "Real"]
        )

        display.plot()

        plt.title(
            f"Confusion Matrix - {name}"
        )

        filename = name.lower().replace(
            " ",
            "_"
        )

        plt.savefig(
            os.path.join(
                MODEL_DIR,
                f"confusion_matrix_{filename}.png"
            ),
            bbox_inches="tight"
        )

        plt.close()

        # Select best model based on accuracy
        if accuracy > best_accuracy:

            best_accuracy = accuracy

            best_model = model

            best_model_name = name

    return (
        best_model,
        best_model_name,
        results
    )

def main():

    print("\n========================================")
    print("     FAKE NEWS DETECTION SYSTEM")
    print("========================================")

    # Create model folder if it does not exist
    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    data = load_data()

    # --------------------------------------------------------
    # Preprocess dataset
    # --------------------------------------------------------

    data = preprocess_data(data)

    # --------------------------------------------------------
    # Input and output
    # --------------------------------------------------------

    X = data["clean_content"]

    y = data["label"]

    # --------------------------------------------------------
    # Train/Test Split
    # --------------------------------------------------------

    print("\nSplitting dataset...")

    X_train_text, X_test_text, y_train, y_test = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y
    )

    print(
        "Training samples:",
        len(X_train_text)
    )

    print(
        "Testing samples :",
        len(X_test_text)
    )

    # --------------------------------------------------------
    # TF-IDF Feature Extraction
    # --------------------------------------------------------

    print("\nCreating TF-IDF features...")

    vectorizer = TfidfVectorizer(

        max_df=0.7,

        min_df=2,

        ngram_range=(1, 2)
    )

    X_train = vectorizer.fit_transform(
        X_train_text
    )

    X_test = vectorizer.transform(
        X_test_text
    )

    print(
        "Number of features:",
        X_train.shape[1]
    )

    # --------------------------------------------------------
    # Train Machine Learning Models
    # --------------------------------------------------------

    (
        best_model,
        best_model_name,
        results
    ) = train_models(

        X_train,
        X_test,
        y_train,
        y_test
    )

    # --------------------------------------------------------
    # Save TF-IDF Vectorizer
    # --------------------------------------------------------

    vectorizer_path = os.path.join(
        MODEL_DIR,
        "tfidf_vectorizer.pkl"
    )

    joblib.dump(
        vectorizer,
        vectorizer_path
    )

    # --------------------------------------------------------
    # Save Best Model
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        "best_model.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    # --------------------------------------------------------
    # Save Model Information
    # --------------------------------------------------------

    meta = {

        "best_model": best_model_name,

        "best_accuracy": results[
            best_model_name
        ]["accuracy"],

        "random_state": RANDOM_STATE,

        "test_size": TEST_SIZE
    }

    meta_path = os.path.join(
        MODEL_DIR,
        "meta.pkl"
    )

    joblib.dump(
        meta,
        meta_path
    )

    # --------------------------------------------------------
    # Save Results
    # --------------------------------------------------------

    results_path = os.path.join(
        MODEL_DIR,
        "results.json"
    )

    with open(
        results_path,
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Display Final Results
    # --------------------------------------------------------

    print("\n========================================")
    print("        TRAINING COMPLETED")
    print("========================================")

    print(
        "\nBest Model:",
        best_model_name
    )

    print(
        "Best Accuracy:",
        round(
            results[best_model_name]["accuracy"],
            4
        )
    )

    print("\nAll Model Results:")

    for model_name, metrics in results.items():

        print("\n", model_name)

        print(
            "Accuracy :",
            round(metrics["accuracy"], 4)
        )

        print(
            "Precision:",
            round(metrics["precision"], 4)
        )

        print(
            "Recall   :",
            round(metrics["recall"], 4)
        )

        print(
            "F1 Score :",
            round(metrics["f1_score"], 4)
        )

    print("\nSaved files:")

    print(
        "-",
        vectorizer_path
    )

    print(
        "-",
        model_path
    )

    print(
        "-",
        meta_path
    )

    print(
        "-",
        results_path
    )

    print("\n========================================")
    print("Next step: run app.py")
    print("========================================")


# ============================================================
# 7. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()