from pathlib import Path

from datasets import load_dataset

ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
output_dir = Path(__file__).resolve().parent / "wikitext-2-raw-v1"
ds.save_to_disk(str(output_dir))