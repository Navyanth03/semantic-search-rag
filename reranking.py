from sentence_transformers import SentenceTransformer, CrossEncoder, util


docs = [
    "Employees get 20 days of paid leave each year.",
    "Reset your password from the account settings page.",
    "The company pays up to $2,000 per year for job-related courses.",
    "Laptops are replaced every three years.",
    "Expense reports are due by the fifth of each month.",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

doc_vectors = model.encode(docs)


def search(question, top_k=3):
    query_vector = model.encode(question, convert_to_tensor=True)

    hits=util.semantic_search(query_vector, doc_vectors, top_k=top_k)[0]

    candidates=[]

    for hit in hits:
        index = hit["corpus_id"]
        score = hit["score"]

        candidates.append({
            "document": docs[index],
            "search_score": score
        })

    return candidates


def rerank(question, candidates):
    pairs=[]

    for candidate in candidates:
        pairs.append((question, candidate["document"]))

    scores = reranker.predict(pairs)

    for i in range(len(candidates)):
        candidates[i]["rerank_score"]=float(scores[i])

    candidates.sort(
        key= lambda x: x["rerank_score"],
        reverse=True
    )

    return candidates


questions = [
    "Can I take a vacation?",
    "Can I take sick leave?",
    "Will I get money to learn new skills?",
    "What is the capital of France?"
]

for question in questions:
    candidates = search(question, top_k=3)
    results = rerank(question, candidates)

    print(f"\nQuestion: {question}")

    for result in results:
        print(result["document"])
        print(f"Search score: {result['search_score']:.4f}")
        print(f"Rerank score: {result['rerank_score']:.4f}")
        print()

    print(f"Top rerank score: {results[0]['rerank_score']:.4f}")
    print("-" * 60)



