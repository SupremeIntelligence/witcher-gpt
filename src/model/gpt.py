import torch
import torch.nn as nn

from .transformer import TransformerBlock
from .embeddings import GPTEmbeddings

class GPT(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 d_model: int,
                 num_heads: int,
                 num_layers: int,
                 context_length: int,
                 d_ff: int,
                 dropout: float = 0.1):

        super().__init__()

        self.embeddings = GPTEmbeddings(
            vocab_size,
            d_model,
            context_length
        )

        self.blocks = nn.Sequential(*[TransformerBlock(
            d_model,
            num_heads,
            context_length,
            d_ff,
            dropout
        ) for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        self.apply(self._init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.embeddings(x)
        x = self.blocks(x)
        logits = self.lm_head(self.final_norm(x))

        return logits

    def _init_weights(self, module: nn.Module) -> None:

        std = 0.02
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0, std=std)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0, std=std)

        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        




