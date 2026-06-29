import torch
from config import *


class CharDataset:
    def __init__(self, text):

        chars = sorted(list(set(text)))

        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

        self.vocab_size = len(chars)

        self.data = torch.tensor(
            self.encode(text),
            dtype=torch.long
        )

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, tokens):
        return "".join(
            self.itos[int(i)] for i in tokens
        )

    def get_batch(self):

        ix = torch.randint(
            len(self.data) - MAX_SEQ_LEN,
            (BATCH_SIZE,)
        )

        x = torch.stack([
            self.data[i:i+MAX_SEQ_LEN]
            for i in ix
        ])

        y = torch.stack([
            self.data[i+1:i+MAX_SEQ_LEN+1]
            for i in ix
        ])

        return x.to(DEVICE), y.to(DEVICE)