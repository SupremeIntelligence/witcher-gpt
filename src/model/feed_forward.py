import torch
import torch.nn as nn

class FeedForwardNetwork(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_ff: int,
                 dropout: float = 0.1
                 ):

        super().__init__()

        self.net = nn.Sequential(
            linear1 = nn.Linear(d_model, d_ff),
            gelu = nn.GELU(),
            linear2 = nn.Linear(d_ff, d_model),
            dropout = nn.Dropout(p=dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        return self.net(x)
