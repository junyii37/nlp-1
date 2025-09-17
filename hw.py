def decode_utf8_bytes(bytestring: bytes) -> str:
    i = 0
    s = ""

    while i < len(bytestring):
        b0 = bytestring[i]

        # 单字节
        if b0 >> 7 == 0:
            s += chr(b0); i += 1
            continue
        # 双字节
        if b0 >> 5 == 0b110:
            n_bytes = 2
        # 三字节
        elif b0 >> 4 == 0b1110:
            n_bytes = 3
        # 四字节
        elif b0 >> 3 == 0b11110:
            n_bytes = 4
        # 非法首字节
        else:
            raise ValueError(f"Invalid UTF-8 first byte: {b0}")

        # 取完整字节序列并解码
        b_seq = bytestring[i:i+n_bytes]
        s += b_seq.decode('utf-8')
        i += n_bytes

    return s



# # x = "你好".encode('utf-8')
# x = bytes([0xff, 0x00])
# print(f"Input: {x}")
# # print(f"Answer: {x.decode('utf-8')}")
# y = decode_utf8_bytes(x)
# print(f"The decode of input is {y}")

from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1

        return loss

weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1e2)

for t in range(10):
    opt.zero_grad()
    loss = (weights**2).mean()
    print(loss.cpu().item())
    loss.backward()
    opt.step()



