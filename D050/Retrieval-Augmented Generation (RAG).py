
# Day 50: Retrieval-Augmented Generation (RAG)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

# 1. Sample knowledge base
documents = [
    "Machine Learning enables computers to learn from data.",
    "Deep Learning uses neural networks with multiple layers.",
    "Python is widely used for Artificial Intelligence development.",
    "Natural Language Processing helps computers understand human language.",
    "RAG combines information retrieval with language generation.",
    "Transformers are widely used in modern NLP applications."
]

# 2. Convert documents into TF-IDF vectors
vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(documents)

# 3. Retrieve relevant documents
def retrieve_documents(question, top_k=2):

    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    results = [documents[i] for i in top_indices]

    return results

# 4. Load Question Answering model
qa_model = pipeline(
    "question-answering",
    model="distilbert/distilbert-base-cased-distilled-squad"
)

# 5. RAG question-answering function
def rag_answer(question):

    retrieved_docs = retrieve_documents(question)

    context = " ".join(retrieved_docs)

    result = qa_model(
        question=question,
        context=context
    )

    print("\nRetrieved Documents:")
    for doc in retrieved_docs:
        print("-", doc)

    print("\nGenerated Answer:")
    print(result["answer"])

# 6. User interaction
print("===== RAG QUESTION ANSWERING SYSTEM =====")

while True:

    question = input("\nAsk a question (type exit to stop): ")

    if question.lower() == "exit":
        break

    rag_answer(question)