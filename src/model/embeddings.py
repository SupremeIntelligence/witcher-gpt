import torch
import torch.nn as nn

class GPTEmbeddings(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            d_model: int,
            context_length: int,
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(context_length, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, T = x.shape

        if T > self.pos_embedding.num_embeddings:
            raise ValueError("Sequence exceeds maximum context length")

        token_emb = self.token_embedding(x)

        positions = torch.arange(T, device = x.device)
        pos_emb = self.pos_embedding(positions)

        return token_emb + pos_emb