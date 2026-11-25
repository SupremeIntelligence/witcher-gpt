import torch
import torch.nn as nn
import math
from pathlib import Path

from time import perf_counter

from src.data.dataset import get_batch

@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
    context_length: int,
    batch_size: int,
    eval_steps: int
) -> float:

    was_training = model.training
    model.eval()

    losses = []

    for _ in range(eval_steps):

        x, y = get_batch(data, batch_size, context_length)
        x, y = x.to(device), y.to(device)

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        losses.append(loss.item())

    model.train(was_training)

    return sum(losses) / len(losses)


def train(
        model: nn.Module,
        train_data: torch.Tensor,
        val_data: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        scheduler,
        criterion: nn.Module,
        device: torch.device,
        context_length: int,
        batch_size: int,
        total_steps: int,
        eval_interval: int,
        eval_steps: int,
        max_grad_norm: float,
        checkpoint_dir: Path
) -> dict:

    history = {
        "step": [],
        "batch_loss": [],
        "learning_rate": [],
        "grad_norm": [],
        "eval_step": [],
        "train_loss": [],
        "val_loss": [],
        "train_perplexity": [],
        "val_perplexity": []
    }

    start_time = perf_counter()

    best_val_loss = float("inf")

    model.train()

    for step in range(total_steps):

        x, y = get_batch(train_data, batch_size, context_length)
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1))

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm
        )
        current_lr = optimizer.param_groups[0]["lr"]

        optimizer.step()
        scheduler.step()

        history["step"].append(step+1)
        history["batch_loss"].append(loss.item())
        history["learning_rate"].append(current_lr)
        history["grad_norm"].append(grad_norm.item())


        if (step+1) % eval_interval == 0 or step + 1 == total_steps:

            train_loss = evaluate(
                model,
                train_data,
                criterion,
                device,
                context_length,
                batch_size,
                eval_steps
            )

            val_loss = evaluate(
                model=model,
                data=val_data,
                criterion=criterion,
                device=device,
                context_length=context_length,
                batch_size=batch_size,
                eval_steps=eval_steps
            )

            train_perplexity = math.exp(train_loss)
            val_perplexity = math.exp(val_loss)

            history["eval_step"].append(step + 1)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_perplexity"].append(train_perplexity)
            history["val_perplexity"].append(val_perplexity)

            elapsed_time = perf_counter() - start_time

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    step + 1,
                    history,
                    best_val_loss,
                    checkpoint_dir / "best.pt"
                )
                
            save_checkpoint(model,
                            optimizer,
                            scheduler,
                            step+1,
                            history,
                            best_val_loss,
                            checkpoint_dir / "last.pt"
                            )

            print(
                f"Step {step + 1}/{total_steps} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_perplexity:.2f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {elapsed_time:.2f}s"
            )
    return history


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    history: dict,
    best_val_loss: float,
    path: Path
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "history": history,
        "best_val_loss": best_val_loss
    }

    torch.save(checkpoint, path)
