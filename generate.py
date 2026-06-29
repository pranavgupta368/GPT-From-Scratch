import torch
import torch.nn.functional as F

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

model.load_state_dict(
    torch.load(
        "gpt_model.pth",
        map_location=DEVICE
    )
)

model.eval()


@torch.no_grad()
def generate(model, prompt, max_new_tokens=200):

    x = torch.tensor(
        dataset.encode(prompt),
        dtype=torch.long
    ).unsqueeze(0).to(DEVICE)

    for _ in range(max_new_tokens):

        x_cond = x[:, -MAX_SEQ_LEN:]

        logits = model(x_cond)

        logits = logits[:, -1, :]

        probs = F.softmax(
            logits,
            dim=-1
        )

        next_token = torch.argmax(
            probs,
            dim=-1,
            keepdim=True
        )

        x = torch.cat(
            [x, next_token],
            dim=1
        )

    return dataset.decode(
        x[0].cpu().tolist()
    )


print(generate(model, "ROMEO:"))