from rag import search, answer

tests = [
    {"question": "How often are laptops replaced?", "correct_doc": 3, "must_contain": "three years"},
    {"question": "Can I take a vacation?", "correct_doc": 0, "must_contain": "20 days"},
    {"question": "What is the capital of France?", "correct_doc": None, "must_contain": "I don't know"},
]


search_passed = 0
search_total = 0
answer_passed = 0
answer_total = 0

for test in tests:
    question = test["question"]

    print("\nQuestion :", question)

    documents = search(question, top_k=3)

    positions = []

    for doc in documents:
        positions.append(doc["index"])

    print("Retrieved positions:", positions)

    if test["correct_doc"] is not None:
        search_total+=1

        if test["correct_doc"] in positions:
            search_passed +=1
            print("Search: PASS")
        else:
            print("Serach:FAIL")
    else:
        print("Search: Skipped")

    response = answer(question)

    print("Answer: ", response)

    answer_total+=1

    if test["must_contain"].lower() in response.lower():
        answer_passed+=1
        print("Answer check: PASS")
    else:
        print("Answer check: FAIL")


print("\n--- Evaluation Results ---")

print(f"Search: {search_passed}/{search_total}")
print(f"Answers: {answer_passed}/{answer_total}")
    