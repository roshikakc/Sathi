
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Words that look like filler but change the meaning of a sentence.
KEEP_WORDS = {'no', 'nor', 'not', 'never'}
STOP_WORDS = set(stopwords.words('english')) - KEEP_WORDS
lemmatizer = WordNetLemmatizer()


def preprocess_text(text, remove_stopwords=True):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("\u2019", "'")

    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\brt\b", " ", text)

    text = text.replace("can't", "cannot").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'m\b", " am", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'d\b", " would", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    tokens = word_tokenize(text)

    # Stopword filtering
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    # Remove single-character tokens
    tokens = [t for t in tokens if len(t) > 1]

    # Lemmatization
    tokens = [
        lemmatizer.lemmatize(lemmatizer.lemmatize(t, 'v'), 'n')
        for t in tokens
    ]

    return " ".join(tokens)


if __name__ == "__main__":
    samples = [
        "I'm feeling so OVERWHELMED and I can't stop worrying!!",
        "I am not happy anymore. Nothing matters, I feel hopeless.",
        "RT @no_onespecixl: Know one enjoys my company http://t.co/abc",
        "I didn’t sleep and I’m so tired. I don’t see a point.",
        "I had a great day and feel happy and productive",
    ]

    for s in samples:
        print("IN :", s)
        print("OUT:", preprocess_text(s), "\n")
