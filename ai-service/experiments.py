import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from train import load_clean_data


def build_model(C=0.5, class_weight=None):
    """TF-IDF + Linear SVC in one object, so each CV fold learns its own vocabulary."""
    return make_pipeline(
        TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                        min_df=2, max_df=0.9, sublinear_tf=True),
        LinearSVC(C=C, class_weight=class_weight, max_iter=10000))


def training_part(df):
    """Same split as train.py. We keep ONLY the training part: the test set stays untouched."""
    X_train, _, y_train, _ = train_test_split(
        df['text'], df['label'], test_size=0.15, random_state=42, stratify=df['label'])
    return X_train, y_train


def evaluate(name, X, y, C=0.5, class_weight=None):
    start = time.time()
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_validate(build_model(C, class_weight), X, y, cv=folds,
                            scoring=['accuracy', 'f1_macro'])
    accuracy = scores['test_accuracy'].mean()
    macro_f1 = scores['test_f1_macro'].mean()
    print("%-34s accuracy=%.4f  macro-F1=%.4f  (%.0fs)" % (name, accuracy, macro_f1, time.time() - start))
    return macro_f1


def main():
    X, y = training_part(load_clean_data())

    print("\nExperiment A: which C value?")
    results = {}
    for C in [0.1, 0.25, 0.5, 1, 2]:
        results[C] = evaluate("C = %s" % C, X, y, C=C)
    best_C = max(results, key=results.get)
    print("-> best C:", best_C)

    print("\nExperiment B: class weights (with C = %s)" % best_C)
    f1_plain = evaluate("no class weights", X, y, C=best_C)
    f1_balanced = evaluate("class_weight = balanced", X, y, C=best_C, class_weight='balanced')
    best_weight = 'balanced' if f1_balanced > f1_plain else None
    print("-> best class_weight:", best_weight)

    print("\nExperiment C: stop-word removal (with the best settings so far)")
    f1_with = evaluate("stop words removed (current)", X, y, C=best_C, class_weight=best_weight)
    df_all = load_clean_data(remove_stopwords=False, clean_path='data/cleaned_with_stopwords.csv')
    X2, y2 = training_part(df_all)
    f1_without = evaluate("stop words kept", X2, y2, C=best_C, class_weight=best_weight)
    print("-> better:", "remove stop words" if f1_with >= f1_without else "keep stop words")

    print("\nDone. These scores come from cross-validation on the TRAINING data only.")


if __name__ == '__main__':
    main()