
import torch
import torch.nn as nn

# Transformer Encoder Model
class TransformerModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads):
        super().__init__()

        self.embedding = nn.Linear(input_dim, hidden_dim)

        self.attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(hidden_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        x = self.embedding(x)

        attention_output, weights = self.attention(
            x, x, x
        )

        x = self.norm1(x + attention_output)

        ff_output = self.feed_forward(x)

        output = self.norm2(x + ff_output)

        return output, weights


# Create sample input
x = torch.rand(2, 5, 8)

model = TransformerModel(
    input_dim=8,
    hidden_dim=16,
    num_heads=4
)

output, attention_weights = model(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
print("Attention Weights Shape:", attention_weights.shape)
print("Transformer Output:\n", output)
