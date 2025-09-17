import argparse
import os
import time
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from adapters import (cross_entropy, AdamW, lr_cosine_schedule, gradient_clipping, get_batch, save_checkpoint,
                           load_checkpoint, TransformerLM)


def parse_args():
    p = argparse.ArgumentParser(description="Training loop arguments.")
    # data
    p.add_argument("--data_path", type=str, default="../results/token_ids.bin", help="Path to token array file")
    p.add_argument("--tokens_dtype", type=str, default="uint16", help="dtype string for np.memmap")
    p.add_argument("--out_dir", type=str, default="../results/checkpoints", help="Path to save checkpoints/logs")
    p.add_argument("--log_dir", type=str, default="../results/log", help="Path to log")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")

    # model
    p.add_argument("--vocab_size", type=int, default=10000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)  # 4
    p.add_argument("--d_model", type=int, default=512) # 768
    p.add_argument("--num_heads", type=int, default=16)
    p.add_argument("--d_ff", type=int, default=2048)  # 1344, 3072
    p.add_argument("--rope_theta", type=float, default=10000.0)

    # training
    p.add_argument("--batch_size", type=int, default=32)  # 8
    p.add_argument("--max_iters", type=int, default=50000)  # 20000
    p.add_argument("--eval_interval", type=int, default=1000)  # 500
    p.add_argument("--save_interval", type=int, default=5000)  # 2000
    p.add_argument("-val_ratio", type=float, default=0.2)

    # optimizer / lr schedule
    p.add_argument("--lr", type = float, default=1e-3)
    p.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--warmup_iters", type=int, default=4000) # 1000
    p.add_argument("--cycle_iters", type=int, default=4000)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--max_lr", type=float, default=None)  # if None use --lr as max

    # other
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="float32")
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--grad_clip", type=float, default=1.0)

    return p.parse_args()

def make_memmap(path, dtype_str):
    if path.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
    else:
        arr = np.memmap(path, dtype=dtype_str, mode="r")
    return arr

def evaluate(model, data_arr, iters_eval, batch_size, context_length, device, dtype_str, cross_entropy_fn):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(iters_eval):
            data, target = get_batch(data_arr, batch_size, context_length, device)
            logits = model(data)
            loss = cross_entropy(logits, target)
            total_loss += loss.item()

    model.train()
    return total_loss / iters_eval



def main():
    args = parse_args()
    print(f"Using device: {args.device}")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype, np.uint16)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # load dataset with memmap
    tokens = make_memmap(args.data_path, args.tokens_dtype)
    n_tokens = len(tokens)
    print(f"Dataset length (tokens): {n_tokens}")

    # train/val dataset split
    n_val = max(1, int(n_tokens * args.val_ratio))
    n_train = n_tokens - n_val
    train_data = tokens[:n_train]
    val_data = tokens[n_train:]

    print(f"Train tokens: {len(train_data)}, Val tokens: {len(val_data)}\n")

    # build model
    max_lr = args.max_lr if args.max_lr is not None else args.lr
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        eps=args.eps,
        device=args.device,
        dtype=dtype,
    )
    model.to(device=device, dtype=dtype)

    # optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.betas),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # optionally restore
    start_iter = 0
    if args.resume:
        print(f"Loading checkpoint {args.resume} ...")
        start_iter = load_checkpoint(args.resume, model, optimizer)

    # init log
    writer = SummaryWriter(log_dir=args.log_dir)

    # training loop
    iters = args.max_iters
    best_val_loss = float("inf")
    running_loss = None
    t0 = time.time()

    for it in tqdm(range(start_iter, iters), desc="Training...", total=iters, unit="iter"):
        # 1. 学习率调度
        lr = lr_cosine_schedule(it, max_lr=max_lr, min_lr=args.min_lr, warmup_iters=args.warmup_iters, cycle_iters=args.cycle_iters)

        for g in optimizer.param_groups:
            g["lr"] = lr

        # 2. 损失计算
        data, target = get_batch(train_data, args.batch_size, args.context_length, device)
        logits = model(data)
        loss = cross_entropy(logits, target)

        # 3. 反向传播，计算梯度
        optimizer.zero_grad()  # 梯度清零
        loss.backward()

        # 4. 梯度裁剪
        if args.grad_clip is not None and args.grad_clip > 0:
            gradient_clipping(model.parameters(), args.grad_clip)

        # 5. 梯度下降，参数优化
        optimizer.step()

        # 6. 记录运行损失
        running_loss = float(loss)
        writer.add_scalar("Loss/train", running_loss, it)
        elapsed = time.time() - t0
        writer.add_scalar("Running Time", elapsed, it)

        # 7. 定期评估
        if (it + 1) % args.cycle_iters == 0 or it == start_iter:
            val_loss = evaluate(model, val_data, max(1, args.eval_interval//10), args.batch_size, args.context_length, device, args.dtype, cross_entropy)
            tqdm.write(f"[iter {it+1}/{iters}] lr={lr:.3e} train_loss={running_loss:.4f} val_loss={val_loss:.4f}")
            writer.add_scalar("Loss/val", val_loss, it)

            # 保存最优模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(args.out_dir, f"best.pt")
                tqdm.write(f"New best val {best_val_loss:.4f}, saving to {best_path}")
                save_checkpoint(model, optimizer, it+1, best_path, args)

        # 8. 定期保存
        if (it+1) % args.save_interval == 0:
            ckpt_path = os.path.join(args.out_dir, f"iter_{it+1}.pt")
            tqdm.write(f"Saving checkpoint to {ckpt_path}")
            save_checkpoint(model, optimizer, it+1, ckpt_path, args)

    # 9. 最后保存
    final_path = os.path.join(args.out_dir, "final.pt")
    print("Training complete, saving final model to", final_path)
    print(f"Final loss: {running_loss:.4f}")
    save_checkpoint(model, optimizer, iters, final_path, args)

    writer.close()


if __name__ == "__main__":
    main()