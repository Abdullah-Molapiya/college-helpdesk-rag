"""
Analyse the unanswered questions with Pandas: which questions and topics keep coming back.
This tells an admin which information is missing from the documents.

Run: python analyze_log.py
"""
import re

import pandas as pd

from config import LOG_FILE

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "for", "in", "on", "what", "how", "when",
             "where", "who", "which", "do", "does", "i", "my", "me", "can", "and", "or", "be",
             "this", "that", "it", "at", "by", "with", "from", "there", "any", "ka", "ki", "ke",
             "kya", "hai", "mein", "kaise", "kab"}

if not LOG_FILE.exists():
    print("No unanswered questions have been logged yet.")
    raise SystemExit

df = pd.read_csv(LOG_FILE)
print(f"Total unanswered questions: {len(df)}")

print("\nBy reason:")
print(df["reason"].value_counts().to_string())

print("\nMost frequently asked questions:")
print(df["question"].str.lower().str.strip().value_counts().head(10).to_string())

words = (df["question"].str.lower().apply(lambda q: re.findall(r"[a-z]{3,}", q))
         .explode().dropna())
words = words[~words.isin(STOPWORDS)]
print("\nTop keywords (topics whose information is missing):")
print(words.value_counts().head(10).to_string())
