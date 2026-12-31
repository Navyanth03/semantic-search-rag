from sentence_transformers import SentenceTransformer, util
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

docs = [
    "Employees get 20 days of paid leave each year.",
    "Reset your password from the account settings page.",
    "The company pays up to $2,000 per year for job-related courses.",
    "Laptops are replaced every three years.",
    "Expense reports are due by the fifth of each month.",
]

model = SentenceTransformer("all-MiniLM-L6-v2")

doc_vectors = model.encode(docs, convert_to_tensor=True)

def search(question, top_k=3):
    query_vector= model.encode(question, convert_to_tensor=True)

    hits = util.semantic_search(
        query_vector, doc_vectors, top_k=top_k
    )[0]

    documents=[]

    for hit in hits:
        index = hit["corpus_id"]

        documents.append({
            "index": index,
            "document":docs[index]
        })

    return documents

def build_prompt(question, documents):
    context = ""

    for i, doc in enumerate(documents):
        context += f"[{i+1}] {doc['document']}\n"

    prompt=f"""
Answer the questions using only the documents below.

Rules:
- Do not use outside knowledge.
- Cite the document number for your answer.
- If the documents do not contain the answer,
  reply exactly: I don't know

Documents:
{context}

Question: {question}

Answer:
"""
    return prompt



def answer(question):
    documents = search(question, top_k=3)

    prompt = build_prompt(question, documents)

    response = client.models.generate_content(
        model = "gemini-3.5-flash-lite",
        contents= prompt
    )

    return response.text.strip()


if __name__ == "__main__":
    questions = [
        "Can I take a vacation?",
        "Will I get money to learn new skills?",
        "How many sick leave days do I get?",
        "What is the capital of France?"
    ]

    for question in questions:
        print("Question:", question)
        print("Answer:", answer(question))
        print()
