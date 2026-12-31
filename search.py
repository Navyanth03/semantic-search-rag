from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = [
    "Employees get 20 days of paid leave each year.",
    "Reset your password from the account settings page.",
    "The company pays up to $2,000 per year for job-related courses.",
    "Laptops are replaced every three years.",
    "Expense reports are due by the fifth of each month.",
]

vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform(docs)

def search(question):
    scores = cosine_similarity(vectorizer.transform([question]), doc_vectors)[0]
    best = scores.argmax()
    print(f"\nQ: {question}")
    print(f"score={scores[best]:.2f}  {docs[best]}" if scores[best] > 0 else "No match")

search("How do I reset my password?")
search("Can I take a vacation?")
search("Will I get money to learn new skills?")