from pathlib import Path

import torch
from torch import nn


class LSTMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_size: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids: torch.Tensor, hidden=None):
        embedded = self.embedding(token_ids)
        outputs, hidden = self.lstm(embedded, hidden)
        return self.output(outputs), hidden


class GRUModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_size: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids: torch.Tensor, hidden=None):
        embedded = self.embedding(token_ids)
        outputs, hidden = self.gru(embedded, hidden)
        return self.output(outputs), hidden


def create_model(model_type: str, **model_config: int) -> nn.Module:
    if model_type == "lstm":
        return LSTMModel(**model_config)
    if model_type == "gru":
        return GRUModel(**model_config)
    raise ValueError(f"Unknown model type: {model_type}")


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model = create_model(checkpoint["model_type"], **checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def generate_text(
    model: nn.Module,
    prompt: str,
    vocabulary: dict[str, int],
    max_new_tokens: int = 40,
    temperature: float = 0.8,
) -> str:
    if not prompt.strip():
        raise ValueError("Enter a prompt to generate text.")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be greater than zero.")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    unknown_id = vocabulary["<unk>"]
    prompt_ids = [vocabulary.get(word, unknown_id) for word in prompt.split()]
    token_ids = torch.tensor([prompt_ids], device=next(model.parameters()).device)
    id_to_word = {index: word for word, index in vocabulary.items()}
    generated_words = []

    model.eval()
    with torch.inference_mode():
        logits, hidden = model(token_ids)
        for _ in range(max_new_tokens):
            probabilities = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            word_id = next_id.item()
            if word_id == vocabulary["<eos>"]:
                break

            generated_words.append(id_to_word[word_id])
            logits, hidden = model(next_id, hidden)

    return " ".join([prompt, *generated_words])
