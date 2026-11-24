import torch
import torch.nn as nn

class CausalSelfAttentionHead(nn.Module):
    def __init__(
            self,
            d_model: int,
            head_size: int,
            context_length: int,
            dropout: float = 0.1
    ):
        
        super().__init__()

        self.head_size = head_size

        self.q_proj = nn.Linear(d_model, head_size, bias=False)
        self.k_proj = nn.Linear(d_model, head_size, bias=False)
        self.v_proj = nn.Linear(d_model, head_size, bias=False)

        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(context_length,
                           context_length,
                           dtype=torch.bool,
                           ),
                diagonal=1
            )
        )

        self.softmax = nn.Softmax(dim=-1)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _, T, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        attention_scores = q @ k.transpose(-2, -1) / self.head_size**0.5

        attention_scores = attention_scores.masked_fill(self.causal_mask[:T, :T], -torch.inf)

        attention_weights = self.softmax(attention_scores)

        attention_weights = self.dropout(attention_weights)
        
        return attention_weights @ v

        
class MultiHeadAttention(nn.Module):
    def __init__(self,
                 num_heads: int,
                 d_model: int,
                 context_length: int,
                 dropout: float = 0.1
                 ):

        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        
        self.head_size = d_model // num_heads

        self.heads = nn.ModuleList([CausalSelfAttentionHead(
            d_model,
            self.head_size,
            context_length,
            dropout
        ) for _ in range(num_heads)])

        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        head_outputs = [head(x) for head in self.heads]

        out = torch.cat(head_outputs, dim=-1)

        out = self.out_proj(out)
        out = self.dropout(out)

        return out



