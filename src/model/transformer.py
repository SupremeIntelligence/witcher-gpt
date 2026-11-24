import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import FeedForwardNetwork

class TransformerBlock(nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 context_length: int,
                 d_ff: int,
                 dropout: float = 0.1):

        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.multi_head_attention = MultiHeadAttention(
            num_heads,
            d_model,
            context_length,
            dropout
        ) 
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(
            d_model,
            d_ff,
            dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x + self.multi_head_attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))

        return x
