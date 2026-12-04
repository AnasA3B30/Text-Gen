from collections.abc import Iterable # something similar to a list
from pathlib import Path

import torch
from datasets import DatasetDict, load_from_disk
from torch.utils.data import Dataset


class TextGenerationDataset(Dataset):
    def __init__(
        self,
        texts: Iterable[str],
        vocabulary: dict[str, int], # build later -> ids are saved in vocabulary
        sequence_length: int = 64, # limit of how long we want our sentence to be
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be greater than zero")

        token_ids = [] # 1 by 1 all words in all sentences are taken apart -> 1st word -> 1, 2nd -> 2.
        for text in texts:
            words = text.split()
            token_ids.extend(vocabulary.get(word, vocabulary["<unk>"]) for word in words)
            if words: # emptiness
                token_ids.append(vocabulary["<eos>"]) # <EOS> -> End of Sentence

        self.token_ids = torch.tensor(token_ids, dtype=torch.long) # int8, float16, float 32
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return max(0, (len(self.token_ids) - 1) // self.sequence_length)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError("dataset index out of range")

        start = index * self.sequence_length # sentence start
        chunk = self.token_ids[start : start + self.sequence_length + 1] # splicing list[start:end] entire sentence
        return chunk[:-1], chunk[1:] # all words except eos, target



def load_wikitext_datasets(
    dataset_dir: str | Path | None = None,
    sequence_length: int = 64,
    vocabulary: dict[str, int] | None = None,
) -> tuple[dict[str, TextGenerationDataset], dict[str, int]]:
    if dataset_dir is None:
        dataset_dir = Path(__file__).resolve().parent / "wikitext-2-raw-v1"

    raw_datasets = load_from_disk(str(dataset_dir))
    if not isinstance(raw_datasets, DatasetDict):
        raise TypeError(f"Expected a saved DatasetDict at {dataset_dir}")

    if vocabulary is None:
        vocabulary = {"<unk>": 0, "<eos>": 1}
        words = sorted(
            {word for text in raw_datasets["train"]["text"] for word in text.split()}
        )
        for word in words:
            vocabulary[word] = len(vocabulary)

    datasets = {
        split: TextGenerationDataset(data["text"], vocabulary, sequence_length)
        for split, data in raw_datasets.items()
    } # datsets['train'], dataset['test'], dataset['val']
    return datasets, vocabulary
