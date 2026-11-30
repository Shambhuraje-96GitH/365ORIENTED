
# Day 47: BERT - Contextual Sentence Embeddings

import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F

# Load pretrained BERT model
MODEL_NAME = "google-bert/bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

model.eval()

# Sample sentences
sentences = [
    "Artificial intelligence is transforming industries.",
    "AI is changing the modern world.",
    "I enjoy playing cricket."
]

# Tokenization
inputs = tokenizer(
    sentences,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

# Generate contextual embeddings
with torch.no_grad():
    outputs = model(**inputs)

# Mean pooling using attention mask
token_embeddings = outputs.last_hidden_state
attention_mask = inputs["attention_mask"].unsqueeze(-1)

masked_embeddings = token_embeddings * attention_mask

sentence_embeddings = (
    masked_embeddings.sum(dim=1) /
    attention_mask.sum(dim=1).clamp(min=1)
)

# Calculate sentence similarity
similarity = F.cosine_similarity(
    sentence_embeddings[0].unsqueeze(0),
    sentence_embeddings[1].unsqueeze(0)
)

print("BERT Sentence Embeddings:")
print(sentence_embeddings.shape)

print("\nSentence 1:", sentences[0])
print("Sentence 2:", sentences[1])

print("\nCosine Similarity:", similarity.item())

# Compare all sentence pairs
print("\nSentence Similarity Matrix:")

similarity_matrix = F.cosine_similarity(
    sentence_embeddings.unsqueeze(1),
    sentence_embeddings.unsqueeze(0),
    dim=2
)

print(similarity_matrix)
