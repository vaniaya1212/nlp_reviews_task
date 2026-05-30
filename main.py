import json
import re
from collections import Counter

import nltk
import pandas as pd
import requests
from bs4 import BeautifulSoup
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from textblob import TextBlob


URLS = [
    "https://www.ifixit.com/Guide/MacBook+Pro+13-Inch+Two+Thunderbolt+Ports+2020+Battery+Replacement/143290",
    "https://www.ifixit.com/Guide/Bose+SoundLink+Color+Battery+Replacement/62837",
]
CSV_FILE = "processed_reviews.csv"
JSON_FILE = "processed_reviews.json"


def prepare_nltk():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]

    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def export_reviews_from_url(url):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    comments = []

    for element in soup.select(".commentContent"):
        text = clean_text(element.get_text(" ", strip=True))

        if 25 <= len(text) <= 1200 and text not in comments:
            comments.append(text)

    return comments


def export_reviews(urls):
    reviews = []

    for url in urls:
        for review in export_reviews_from_url(url):
            reviews.append(
                {
                    "source_url": url,
                    "review": review,
                }
            )

    return reviews


def get_sentiment(polarity):
    if polarity > 0.1:
        return "positive"
    if polarity < -0.1:
        return "negative"
    return "neutral"


def process_review(source_url, text):
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    tokens = word_tokenize(text.lower())
    tokens = [token for token in tokens if token.isalpha()]

    without_stopwords = [token for token in tokens if token not in stop_words]
    stems = [stemmer.stem(token) for token in without_stopwords]
    lemmas = [lemmatizer.lemmatize(token, wordnet.VERB) for token in without_stopwords]

    polarity = TextBlob(text).sentiment.polarity
    sentiment = get_sentiment(polarity)

    return {
        "source_url": source_url,
        "review": text,
        "tokens": tokens,
        "without_stopwords": without_stopwords,
        "stems": stems,
        "lemmas": lemmas,
        "polarity": round(polarity, 4),
        "sentiment": sentiment,
    }


def save_results(results):
    df = pd.DataFrame(results)

    df_for_csv = df.copy()
    for column in ["tokens", "without_stopwords", "stems", "lemmas"]:
        df_for_csv[column] = df_for_csv[column].apply(lambda values: " ".join(values))

    df_for_csv.to_csv(CSV_FILE, index=False, encoding="utf-8")

    with open(JSON_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    return df


def main():
    prepare_nltk()

    reviews = export_reviews(URLS)
    processed_reviews = [
        process_review(item["source_url"], item["review"])
        for item in reviews
    ]
    df = save_results(processed_reviews)

    counts = Counter(df["sentiment"])

    print("Sources:")
    for url in URLS:
        print(f"- {url}")
    print(f"Exported reviews: {len(df)}")
    print(f"Positive reviews: {counts.get('positive', 0)}")
    print(f"Neutral reviews: {counts.get('neutral', 0)}")
    print(f"Negative reviews: {counts.get('negative', 0)}")
    print(f"CSV saved to {CSV_FILE}")
    print(f"JSON saved to {JSON_FILE}")


if __name__ == "__main__":
    main()
