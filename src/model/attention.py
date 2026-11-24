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
            "casual_mask",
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

    def forward(self, x: torch.Tensor):

        _, T, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        attention_scores = q @ torch.transpose(k, 1, 2) / self.head_size**0.5

        attention_scores = attention_scores.masked_fill(self.casual_mask[:T, :T], -torch.inf)

        attention_weights = self.softmax(attention_scores)

        attention_weights = self.dropout(attention_weights)
        
        return attention_weights @ v

        


