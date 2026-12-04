import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from models import load_checkpoint
from text_dataset import load_wikitext_datasets


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained language model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be greater than zero")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    datasets, _ = load_wikitext_datasets(
        args.dataset_dir,
        sequence_length=checkpoint["sequence_length"],
        vocabulary=checkpoint["vocabulary"],
    )
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size)
    if not len(datasets["test"]):
        raise ValueError("The test split contains no sequences.")

    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits, _ = model(inputs)
            loss = loss_function(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            total_loss += loss.item() * targets.numel()
            total_tokens += targets.numel()

    test_loss = total_loss / total_tokens
    perplexity = math.exp(test_loss) if test_loss < 709 else math.inf
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test perplexity: {perplexity:.2f}")


if __name__ == "__main__":
    main()
