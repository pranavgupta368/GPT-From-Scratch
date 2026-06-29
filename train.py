import torch
import torch.nn as nn
import torch.optim as optim

from config import *
from dataset import CharDataset
from models.model import GPT


with open("data/shakespeare.txt","r",encoding="utf-8") as f:
    text = f.read()

dataset = CharDataset(text)

model = GPT(
    vocab_size=dataset.vocab_size,
    d_model=D_MODEL,
    n_heads=N_HEADS,
    n_kv_heads=N_KV_HEADS,
    n_layers=N_LAYERS,
    hidden_dim=FFN_HIDDEN_DIM,
    max_seq_len=MAX_SEQ_LEN,
).to(DEVICE)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss()

losses = []

model.train()

for step in range(MAX_STEPS):

    x, y = dataset.get_batch()

    logits = model(x)

    loss = criterion(
        logits.view(-1, dataset.vocab_size),
        y.view(-1)
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    losses.append(loss.item())

    if step % EVAL_INTERVAL == 0:
        print(
            f"Step {step} | Loss : {loss.item():.4f}"
        )

torch.save(
    model.state_dict(),
    "gpt_model.pth"
)