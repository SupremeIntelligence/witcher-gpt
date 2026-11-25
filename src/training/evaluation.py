import math
import torch
import torch.nn as nn


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data: torch.Tensor,
    device: torch.device,
    context_length: int,
    batch_size: int
) -> dict:

    was_training = model.training
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    x_data = data[:-1].unfold(
        0, context_length, context_length
    )

    y_data = data[1:].unfold(
        0, context_length, context_length
    )

    total_loss = 0.0
    total_tokens = 0

    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    for i in range(0, len(x_data), batch_size):

        x = x_data[i:i + batch_size].to(device)
        y = y_data[i:i + batch_size].to(device)

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        total_loss += loss.item()
        total_tokens += y.numel()

        top5_indices = logits.topk(k=5, dim=-1).indices

        correct = top5_indices == y.unsqueeze(-1)

        top1_correct += correct[..., :1].any(dim=-1).sum().item()
        top3_correct += correct[..., :3].any(dim=-1).sum().item()
        top5_correct += correct[..., :5].any(dim=-1).sum().item()

    mean_loss = total_loss / total_tokens

    model.train(was_training)

    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "top1_accuracy": top1_correct / total_tokens,
        "top3_accuracy": top3_correct / total_tokens,
        "top5_accuracy": top5_correct / total_tokens,
        "evaluated_tokens": total_tokens
    }