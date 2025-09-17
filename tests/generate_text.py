import argparse
import torch
import numpy as np

from adapters import generate, load_checkpoint, TransformerLM, Tokenizer, load_vocab, load_merges

def parse_args():
    p = argparse.ArgumentParser(description="Arguments for generating text")

    p.add_argument("--prompt", type=str, default="Once upon a time", help="Prompt from user")
    p.add_argument("--temperature", type=float, default=0.7, help="Temperature of generating")  # 0.8
    p.add_argument("--threshold", type=float, default=0.9, help="Threshold of top-p sampling")  # 0.95
    p.add_argument("--max_num", type=int, default=None, help="Max number of output tokens")
    p.add_argument("--max_length", type=int, default=200, help="Default max length of output tokens")

    p.add_argument("--model_path", type=str, default="../results/checkpoints/best.pt", help="Path to model")
    p.add_argument("--vocab_path", type=str, default="../results/vocab/vocab.json", help="Path to vocabulary")
    p.add_argument("--merges_path", type=str, default="../results/merges/merges.json", help="Path to merges list")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")


    return p.parse_args()

def main():
    """
    此函数主要用于生成文本
    """
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # 创建 tokenizer
    vocab, merges = load_vocab(args.vocab_path), load_merges(args.merges_path)
    tokenizer = Tokenizer(vocab, merges)

    # 创建模型
    _, model_args = load_checkpoint(args.model_path)
    model = TransformerLM(
        vocab_size=model_args.vocab_size,
        context_length=model_args.context_length,
        num_layers=model_args.num_layers,
        d_model=model_args.d_model,
        num_heads=model_args.num_heads,
        d_ff=model_args.d_ff,
        rope_theta=model_args.rope_theta,
        eps=model_args.eps,
        device=torch.device(device),
        dtype=getattr(torch, model_args.dtype, np.uint16),
    )
    model.to(device=torch.device(device), dtype=getattr(torch, model_args.dtype, np.uint16))

    # 生成文本
    text = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        temperature=args.temperature,
        threshold=args.threshold,
        max_num=args.max_num,
        max_length=args.max_length,
        device=torch.device(device)
    )

    print(text)

    return text

if __name__ == "__main__":
    main()

