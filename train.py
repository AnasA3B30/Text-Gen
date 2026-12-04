import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from models import create_model
from text_dataset import load_wikitext_datasets


def run_epoch(model, data_loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0
    loss_function = nn.CrossEntropyLoss()

    with torch.set_grad_enabled(training):
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits, _ = model(inputs)
            loss = loss_function(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * targets.numel()
            total_tokens += targets.numel()

    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description="Train a WikiText language model.")
    parser.add_argument("--model", choices=["lstm", "gru"], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.sequence_length < 1:
        parser.error("--epochs, --batch-size, and --sequence-length must be positive")
    if (
        args.learning_rate <= 0
        or args.num_layers < 1
        or args.embedding_dim < 1
        or args.hidden_size < 1
    ):
        parser.error("Learning rate and model dimensions must be positive")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(42)
    datasets, vocabulary = load_wikitext_datasets(
        args.dataset_dir,
        sequence_length=args.sequence_length,
    )
    if not len(datasets["train"]) or not len(datasets["validation"]):
        raise ValueError("Training and validation splits must contain sequences.")

    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        datasets["validation"],
        batch_size=args.batch_size,
    )
    model_config = {
        "vocab_size": len(vocabulary),
        "embedding_dim": args.embedding_dim,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
    }
    model = create_model(args.model, **model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"{args.model}.pt"
    best_validation_loss = math.inf

    print(f"Training {args.model.upper()} on {device}; vocabulary: {len(vocabulary)}")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        validation_loss = run_epoch(model, validation_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train loss: {train_loss:.4f} "
            f"validation loss: {validation_loss:.4f} "
            f"perplexity: "
            f"{math.exp(validation_loss) if validation_loss < 709 else math.inf:.2f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_type": args.model,
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "vocabulary": vocabulary,
                    "sequence_length": args.sequence_length,
                    "validation_loss": validation_loss,
                    "epoch": epoch,
                },
                checkpoint_path,
            )

    print(f"Best checkpoint saved to {checkpoint_path.resolve()}")


if __name__ == "__main__":
    main()
