import argparse, os

from adapters import run_train_bpe, Tokenizer
from cs336_basics.pretokenization_example import find_chunk_boundaries


def parse_args():
    p = argparse.ArgumentParser(description="Arguments for training tokenizer")

    p.add_argument("--data_path", type=str, default="../data/TinyStories/TinyStories-train.txt",
                   help="Path to training text.")
    p.add_argument("--vocab_size", type=int, default=10000, help="Max vocabulary size")
    p.add_argument("--special_tokens", type=str, nargs="*", default=["<|endoftext|>"], help="Special tokens list")
    p.add_argument("--num_chunks", type=int, default=28, help="Number of chunks for training tokenizer")

    p.add_argument("--out_path", type=str, default="../results/token_ids.bin", help="Path to encoded training text")

    return p.parse_args()

def main():
    """
    此函数用于训练 Tokenizer，并且对训练文本进行编码。
    """
    args = parse_args()

    vocab, merges = run_train_bpe(
        input_path=args.data_path,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens
    )

    print("正在编码训练文本...")

    tokenizer = Tokenizer(
        vocab = vocab,
        merges = merges,
        special_tokens = args.special_tokens
    )

    with open(args.data_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, args.num_chunks, b"<|endoftext|>")

        def iter_chunks(f, boundaries):
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                f.seek(start)
                yield f.read(end - start).decode("utf-8", errors="ignore")

        with open(args.out_path, "wb") as out_f:
            for id_ in tokenizer.encode_iterable(iter_chunks(f, boundaries)):
                out_f.write(id_.to_bytes(2, "little"))

    print(f"训练文本编码完毕！编码文本保存至 {args.out_path}")

if __name__ == "__main__":
    main()






