"""
Self-contained Kaggle GPU T4 training script for `nexus-lens` (English basic chat).
Paste into a Kaggle Notebook cell with Accelerator = GPU T4 x2 (or T4).
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# 1. Tiny English conversational corpus (replace with DailyDialog/OpenAssistant on Kaggle)
DIALOGUE_DATA = (
    """
User: Hello! How are you today?
Assistant: I am doing great, thank you! How can I help you?
User: What is your name?
Assistant: My name is Nexus-Lens, a compact AI assistant.
User: Can you help me learn Python?
Assistant: Of course! Start with variables, loops, and functions.
User: Tell me a short fact about space.
Assistant: One day on Venus is longer than one year on Venus.
User: Good night!
Assistant: Good night! Have a wonderful rest.
User: What is 2 plus 2?
Assistant: 2 plus 2 equals 4.
User: Thank you for your help.
Assistant: You are very welcome! Ask me anything anytime.
"""
    * 40
)

chars = sorted(set(DIALOGUE_DATA))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(chars)
data = torch.tensor([stoi[c] for c in DIALOGUE_DATA], dtype=torch.long)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class AttentionLensBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=8, n_kv_heads=2, d_ff=768):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # Attention Lens learnable per-head temperature
        self.lens_raw_temp = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5413))

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)
        repeat = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

        temp = F.softplus(self.lens_raw_temp).clamp(min=1e-3)
        scale = temp / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(out)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class NexusLens(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=6, n_heads=8, n_kv_heads=2, d_ff=768):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [AttentionLensBlock(d_model, n_heads, n_kv_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying

    def forward(self, idx, targets=None):
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=80, temp=0.8):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -128:])
            probs = F.softmax(logits[:, -1, :] / temp, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def get_batch(batch_size=16, seq_len=128):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(DEVICE)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(DEVICE)
    return x, y


def main():
    model = NexusLens(vocab_size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    print(f"Device: {DEVICE} | Params: {sum(p.numel() for p in model.parameters()):,}")
    t0 = time.time()
    for step in range(1, 301):
        x, y = get_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 1 or step % 50 == 0:
            print(f"step {step:3d}/300 | loss={loss.item():.4f} | elapsed={time.time() - t0:.1f}s")

    torch.save(model.state_dict(), "nexus_lens_en_chat.pt")
    prompt = "User: Hello! What is your name?\nAssistant:"
    idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=DEVICE)
    out = model.generate(idx, max_new_tokens=80)
    print("\n--- SAMPLE CHAT ---")
    print("".join(itos[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
