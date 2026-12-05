
# Day 49: BERT-Based Question Answering System

from transformers import pipeline

# Load pretrained Question Answering model
qa_pipeline = pipeline(
    "question-answering",
    model="distilbert/distilbert-base-cased-distilled-squad"
)

# Sample context
context = """
Artificial Intelligence is a branch of computer science.
Machine Learning is a subset of Artificial Intelligence.
Deep Learning uses neural networks to learn complex patterns.
BERT is a transformer-based model developed by Google.
It is widely used for natural language processing tasks.
"""

# Display context
print("\n===== BERT QUESTION ANSWERING SYSTEM =====")
print("\nContext:")
print(context)

# Ask questions continuously
while True:

    question = input("\nEnter your question (or 'exit'): ")

    if question.lower() == "exit":
        print("Exiting Question Answering System.")
        break

    # Generate answer
    result = qa_pipeline(
        question=question,
        context=context
    )

    print("\nAnswer:", result["answer"])
    print("Confidence Score:", round(result["score"], 4))
