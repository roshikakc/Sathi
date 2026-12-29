import os
import time

import joblib
import matplotlib
matplotlib.use('Agg')                       # save charts as files, do not open windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from preprocess import preprocess_text

DATA_PATH = 'data/Combined Data.csv'
CLEAN_PATH = 'data/cleaned.csv'             # cache, so cleaning runs only once
MODEL_DIR = 'models'

LABEL_NAMES = ['Normal', 'Depression', 'Anxiety', 'Stress',
               'Bipolar', 'Suicidal', 'Personality disorder']
LABEL_MAP = {name: i for i, name in enumerate(LABEL_NAMES)}


def load_clean_data(remove_stopwords=True, clean_path=CLEAN_PATH):
    """Step 1: load the CSV, remove bad rows, clean the text."""
    if os.path.exists(clean_path):
        print("Loading cleaned data from", CLEAN_PATH)
        return pd.read_csv(CLEAN_PATH)

    print("Loading raw data...")
    df = pd.read_csv(DATA_PATH)
    print("Raw rows:", len(df))

    df = df.dropna(subset=['statement', 'status'])          # missing text or label
    print("After dropping missing:", len(df))

    df = df.drop_duplicates(subset='statement')             # exact duplicate texts
    print("After removing duplicates:", len(df))

    df['label'] = df['status'].map(LABEL_MAP)               # category name -> number
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    print("Cleaning text (about 1-2 minutes)...")
    start = time.time()
    df['text'] = df['statement'].apply(lambda s: preprocess_text(s, remove_stopwords))
    print("Cleaning took %.0f seconds" % (time.time() - start))

    df = df[df['text'].str.strip() != '']                   # texts that became empty
    df = df.drop_duplicates(subset='text')                  # duplicates created by cleaning
    df = df[['text', 'label']]
    df.to_csv(clean_path, index=False)
    return df


def main():
    df = load_clean_data()
    print("\nFinal dataset size:", len(df))
    print(df['label'].map(lambda i: LABEL_NAMES[i]).value_counts())

    # Step 2: split into training (85%) and test (15%), same category mix in both
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'],
        test_size=0.15, random_state=42, stratify=df['label'])
    print("\nTraining texts:", len(X_train), "| Test texts:", len(X_test))

    # Step 3: TF-IDF (learn the vocabulary from TRAINING data only)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                                 min_df=2, max_df=0.9, sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print("TF-IDF matrix (texts x features):", X_train_tfidf.shape)

    # Step 4: train Linear SVC, wrapped so it can give probabilities
    print("\nTraining the model...")
    start = time.time()
    svc = LinearSVC(C=0.5, max_iter=10000)
    model = CalibratedClassifierCV(svc, cv=3)
    model.fit(X_train_tfidf, y_train)
    print("Training took %.0f seconds" % (time.time() - start))

    # Step 5: test on the 15% the model has never seen
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=LABEL_NAMES, digits=2)
    print("\nAccuracy: %.4f" % accuracy)
    print(report)

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, 'classification_report.txt'), 'w') as f:
        f.write("Accuracy: %.4f\n\n%s" % (accuracy, report))

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=LABEL_NAMES,
        xticks_rotation=45, cmap='Blues', ax=ax)
    ax.set_title("Confusion matrix (accuracy = %.3f)" % accuracy)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'), dpi=150)

    # Step 6: save everything the prediction service will need
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
    joblib.dump(model, os.path.join(MODEL_DIR, 'model.pkl'))
    joblib.dump(LABEL_NAMES, os.path.join(MODEL_DIR, 'label_names.pkl'))
    print("Saved model files to", MODEL_DIR)


if __name__ == '__main__':
    main()