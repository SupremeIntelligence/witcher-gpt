import torch

def get_batch(data: torch.Tensor,
              batch_size: int, 
              context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:

    indices = torch.randint(
        0,
        len(data) - context_length,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i+context_length] for i in indices
    ])

    y = torch.stack([
        data[i+1:i+1+context_length] for i in indices
    ])

    return x,y