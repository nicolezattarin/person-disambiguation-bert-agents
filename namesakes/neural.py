"""The two trained models of the 2023 version, in a compact form."""
import pickle
import time
import types

import torch
from torch import nn
from transformers import BertConfig, BertModel, BertTokenizer


class _TensorsOnly(pickle.Unpickler):
    """The 2018 BERT checkpoint predates PyTorch's safe format, so allow tensors and nothing else."""

    def find_class(self, module, name):
        if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor"),
                              ("torch._utils", "_rebuild_tensor_v2"), ("torch", "FloatStorage")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_checkpoint(path):
    safe = types.SimpleNamespace(Unpickler=_TensorsOnly, load=lambda f, **k: _TensorsOnly(f, **k).load(),
                                 __name__="tensors_only")
    return torch.load(path, weights_only=False, pickle_module=safe)


def load_tokenizer(folder):
    return BertTokenizer(f"{folder}/vocab.txt", do_lower_case=False)


class SiameseLSTM(nn.Module):
    """One bidirectional LSTM reads both snippets, a bilinear layer compares them."""

    def __init__(self, vocab, size=100, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab, size, padding_idx=0)
        self.lstm = nn.LSTM(size, size, num_layers=2, bidirectional=True, batch_first=True)
        self.norm = nn.BatchNorm1d(size)
        self.dropout = nn.Dropout(dropout)
        self.compare = nn.Bilinear(size, size, 50)
        self.head = nn.Sequential(nn.BatchNorm1d(50), nn.ReLU(), nn.Linear(50, 2))

    def read(self, x):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(x["input_ids"]), x["attention_mask"].sum(1), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.norm(self.dropout((h[-2] + h[-1]) / 2))

    def forward(self, batch):
        return self.head(self.compare(self.read(batch[0]), self.read(batch[1])))

    @staticmethod
    def encode(tokenizer, pairs):
        return [tokenizer([p[k] for p in pairs], padding=True, truncation=True, max_length=200,
                          return_tensors="pt") for k in (0, 1)]


class MaskBert(nn.Module):
    """BERT reads both snippets together; the states of the masked names are averaged and classified."""

    def __init__(self, folder):
        super().__init__()
        self.bert = BertModel(BertConfig.from_json_file(f"{folder}/bert_config.json"), add_pooling_layer=False)
        state = load_checkpoint(f"{folder}/pytorch_model.bin")
        state = {k.removeprefix("bert.").replace("gamma", "weight").replace("beta", "bias"): v
                 for k, v in state.items() if k.startswith("bert.") and "pooler" not in k}
        missing = self.bert.load_state_dict(state, strict=False).missing_keys
        assert not [k for k in missing if "position_ids" not in k], missing
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, 100), nn.ReLU(), nn.Linear(100, 2))

    def forward(self, batch):
        states = self.bert(**batch).last_hidden_state
        masked = (batch["input_ids"] == 103).unsqueeze(-1)  # 103 is [MASK]
        return self.head((states * masked).sum(1) / masked.sum(1).clamp(min=1))

    @staticmethod
    def encode(tokenizer, pairs):
        return tokenizer([p[0] for p in pairs], [p[1] for p in pairs], padding=True, truncation=True,
                         max_length=256, return_tensors="pt")


def train(model, tokenizer, pairs, epochs, batch_size, rate, log=print):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    steps = epochs * (len(pairs) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    model.train()
    start, step, running = time.time(), 0, 0.0
    for epoch in range(epochs):
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(epoch)).tolist()
        for i in range(0, len(order) - batch_size + 1, batch_size):
            batch = [pairs[k] for k in order[i:i + batch_size]]
            loss = nn.functional.cross_entropy(model(model.encode(tokenizer, batch)),
                                               torch.tensor([p[2] for p in batch]))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            running = 0.95 * running + 0.05 * loss.item()
            if step % 50 == 0:
                log(f"step {step}/{steps} loss {running / (1 - 0.95 ** step):.3f} {time.time() - start:.0f}s", flush=True)
    return model


def scorer(model, tokenizer, batch_size=32):
    @torch.no_grad()
    def probability(pairs):
        model.eval()
        out = []
        for i in range(0, len(pairs), batch_size):
            out += model(model.encode(tokenizer, pairs[i:i + batch_size])).softmax(-1)[:, 1].tolist()
        return out
    return probability
