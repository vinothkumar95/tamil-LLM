import torch
import sentencepiece as spm
import os

# -----------------------------
# Load tokenizer
# -----------------------------
sp = spm.SentencePieceProcessor()
sp.load("tamil.model")
vocab_size = sp.vocab_size()

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Model definition (same as training)
# -----------------------------
import torch.nn as nn
from torch.nn import functional as F
import math

n_embd = 512
n_head = 8
n_layer = 8
block_size = 512

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        head_size = n_embd // num_heads
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        x = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(x)

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention(n_head)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits


# -----------------------------
# Load checkpoint
# -----------------------------
model = GPT().to(device)
input_file_path = os.path.join(os.path.dirname(__file__), "tamil_gpt_step19500")
ckpt_path = input_file_path   # <-- your file
#model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.load_state_dict(
    torch.load("tamil_gpt_step19500.pt", map_location=device)
)
model.eval()

print("Loaded checkpoint:", ckpt_path)


# -----------------------------
# Generate tokens
# -----------------------------
def generate(prompt, max_tokens=200):

    ids = sp.encode(prompt)
    x = torch.tensor([ids], device=device)

    for _ in range(max_tokens):
        idx_cond = x[:, -block_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)

    return sp.decode(x[0].tolist())


# -----------------------------
# Run generation
# -----------------------------
prompt = "தமிழ் இலக்கியத்தின் வரலாறு"
output = generate(prompt, max_tokens=300)
print(output)
