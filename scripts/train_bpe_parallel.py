# scripts/train_bpe.py
import os, sys, pickle, pathlib
from tests.adapters import run_train_bpe_parallel  # 或你的并行版本

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
INPUT_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt")
TOKENIZER_DIR = pathlib.Path(__file__).resolve().parent.parent / "tokenizer"
VOCAB_PATH = os.path.join(TOKENIZER_DIR, "tinystories_bpe_vocab.pkl")
MERGES_PATH = os.path.join(TOKENIZER_DIR, "tinystories_bpe_merges.pkl")

vocab_size = 10_000
special_tokens = ["<|endoftext|>"]

def main():
    vocab, merges = run_train_bpe_parallel(
        input_path=INPUT_PATH,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        # 显式限制并行度，避免内存压力；根据机器调整
        n_workers=os.cpu_count(),   # 或者小一点，比如 4~8
        batch_docs=1024,
    )
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    with open(VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)
    with open(MERGES_PATH, "wb") as f:
        pickle.dump(merges, f)
    longest_token = max(vocab.values(), key=len)
    print("longest token:", longest_token, "length:", len(longest_token))

if __name__ == "__main__":
    # Windows 多进程的标准做法
    import multiprocessing as mp
    mp.freeze_support()  # 防止在某些环境下再次 spawn
    main()
