
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.optim import AdamW

# 1. Sample dataset
data = {
    "text": [
        "I love this product",
        "This is absolutely amazing",
        "I am very happy",
        "Excellent experience",
        "I hate this product",
        "This is very disappointing",
        "Worst experience ever",
        "I am extremely unhappy"
    ],
    "label": [1, 1, 1, 1, 0, 0, 0, 0]
}

df = pd.DataFrame(data)

# 2. Load pre-trained BERT
model_name = "google-bert/bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

# 3. Create dataset
class SentimentDataset(Dataset):

    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


dataset = SentimentDataset(
    df["text"].tolist(),
    df["label"].tolist()
)

loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. Training setup
optimizer = AdamW(model.parameters(), lr=2e-5)

model.train()

for epoch in range(3):
    total_loss = 0

    for batch in loader:
        optimizer.zero_grad()

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}, "
        f"Loss: {total_loss / len(loader):.4f}"
    )

# 5. Save fine-tuned model
model.save_pretrained("bert_sentiment_model")
tokenizer.save_pretrained("bert_sentiment_model")

# 6. Predict new sentences
model.eval()

def predict_sentiment(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    prediction = torch.argmax(
        outputs.logits, dim=1
    ).item()

    return "Positive" if prediction == 1 else "Negative"


# 7. Test predictions
sentences = [
    "This product is wonderful",
    "I am not satisfied with this service"
]

for sentence in sentences:
    print(sentence, ":", predict_sentiment(sentence))
