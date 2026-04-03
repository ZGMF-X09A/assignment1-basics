# train_bpe_script.py
import os
import sys
import pickle
import pathlib
from tests.adapters import run_train_bpe

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Dataset Path
DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
INPUT_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt")

# Tokenizer Save Path
TOKENIZER_DIR = pathlib.Path(__file__).resolve().parent.parent / "tokenizer"
VOCAB_PATH = os.path.join(TOKENIZER_DIR, "tinystories_bpe_vocab.pkl")
MERGES_PATH = os.path.join(TOKENIZER_DIR, "tinystories_bpe_merges.pkl")

# Training Parameters
vocab_size = 10_000
special_tokens = ["<|endoftext|>"]

def main():
    # Train BPE Tokenizer
    vocab, merges = run_train_bpe(
        input_path=INPUT_PATH,
        vocab_size=vocab_size,
        special_tokens=special_tokens
    )

    # Save the tokenizer
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    with open(VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)
    with open(MERGES_PATH, "wb") as f:
        pickle.dump(merges, f)

    # Print longest token in the vocabulary
    longest_token = max(vocab.values(), key=len)
    print("longest token:", longest_token, "length:", len(longest_token))


if __name__ == "__main__":
    main()


# python -m cProfile -o profile.out train_bpe_profile.py

# import pstats
# stats = pstats.Stats("profile.out")
# stats.sort_stats("cumtime").print_stats(30)


# python -m scalene --html --outfile scalene_report.html train_bpe.py