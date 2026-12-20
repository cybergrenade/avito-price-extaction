"""Score marked candidate windows with fine-tuned RuBERT encoders."""
import json
import re
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .data import VERTICALS, NOISE
from .extended import extended


TITLES = dict(zip(VERTICALS, ("товары", "транспорт", "недвижимость", "услуги")))
SPACE = re.compile(r"\s+")


def clean(text):
    text = NOISE.sub(" ", text)
    return SPACE.sub(" ", text.replace("[", "(").replace("]", ")").replace("₽", " руб ")).strip()


def dialogue(row, cs):
    groups = {}

    for c in cs:
        groups.setdefault(c.message, []).append(c)
    lines = []

    for i, (side, raw) in enumerate(row.messages):
        last = 0
        parts = []

        for c in groups.get(i, []):
            parts.extend([clean(raw[last:c.start]), " [MASK] ", clean(c.text), " "])
            last = c.end

        parts.append(clean(raw[last:]))
        line = "".join(parts).strip()

        if line:
            lines.append(("Продавец: " if side else "Покупатель: ") + line)

    return " ".join(lines)


def windows(ids, marks, budget):
    """Emit every target once. Overlap context only; no candidate is lost at a boundary."""
    j = 0

    while j < len(marks):
        a = max(0, min(marks[j] - budget // 2, len(ids) - budget))
        stop = min(len(ids), a + budget)
        k = j + 1

        while k < len(marks) and marks[k] < stop - (0 if stop == len(ids) else max(8, budget // 6)):
            k += 1

        yield a, stop, j, k
        j = k


def encode(rows, tok, max_len=144):
    starters = {v:[tok.cls_token_id] + tok.encode(t, add_special_tokens=False) + [tok.sep_token_id]
              for v, t in TITLES.items()}
    texts, groups, owners, spans = [], [], [], []
    chunks = []

    for i, r in enumerate(rows):
        cs = extended(r)[0]

        if not cs:
            continue
        groups.append((i, len(owners), len(cs)))
        owners.extend([i] * len(cs))
        spans.extend(c.text for c in cs)
        texts.append(dialogue(r, cs))

    for base in range(0, len(texts), 256):
        tokenized = tok(texts[base:base + 256], add_special_tokens=False, verbose=False)["input_ids"]
        for (i, start, num), ids in zip(groups[base:base + 256], tokenized, strict=True):

            marks = [k for k, t in enumerate(ids) if t == tok.mask_token_id]
            if len(marks) != num:
                raise ValueError(f"Marker count mismatch at row {i}")
            prefix = starters[rows[i].vertical]

            for a, b, j, k in windows(ids, marks, max_len - len(prefix) - 1):
                chunks.append((i, prefix + ids[a:b] + [tok.sep_token_id],
                               [p - a + len(prefix) for p in marks[j:k]], list(range(start + j, start + k))))
                
    z = dict(owners=np.asarray(owners, dtype=int), spans=np.asarray(spans, dtype=str))

    return z, chunks


class PriceNet(nn.Module):
    def __init__(self, source, revision=None):
        super().__init__()
        self.bert = AutoModel.from_pretrained(source, revision=revision, attn_implementation="sdpa")
        d = self.bert.config.hidden_size
        self.classifier = nn.Sequential(nn.Dropout(.15), nn.Linear(d * 2, 96), nn.GELU(),
                                      nn.Dropout(.12), nn.Linear(96, 1))

    def forward(self, ids, mask, i, j):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.classifier(torch.cat((h[i, j], h[i, j + 1]), dim=1)).squeeze(-1)


def batches(chunks, indices, bs):
    order = sorted(indices, key=lambda i:len(chunks[i][1]))
    groups = [order[i:i + bs] for i in range(0, len(order), bs)]
    return groups


def inputs(chunks, group, device):
    n = max(len(chunks[i][1]) for i in group)
    pad = 8 * ((n + 7) // 8)
    ids = np.zeros((len(group), pad), dtype=np.int64)
    attention = np.zeros_like(ids)
    ii, jj, ix = [], [], []

    for i, q in enumerate(group):
        _, tokens, marks, indices = chunks[q]
        ids[i, :len(tokens)] = tokens
        attention[i, :len(tokens)] = 1
        ii.extend([i] * len(marks))
        jj.extend(marks)
        ix.extend(indices)

    ids = torch.from_numpy(ids).to(device)
    return (ids, torch.from_numpy(attention).to(device), torch.tensor(ii, device=device), torch.tensor(jj, device=device)), ix


@torch.inference_mode()
def score(net, chunks, group_ids, n, bs, device, listwise_z=None):
    net.eval()
    out = np.full(n, np.nan, np.float32)

    for group in batches(chunks, group_ids, bs):
        args, ix = inputs(chunks, group, device)
        logits = net(*args).float()
        out[ix] = (logits if listwise_z is not None else torch.sigmoid(logits)).cpu().numpy()

    if listwise_z is not None:
        return probabilities(listwise_z, out)
    
    return out


def configure(net, top_layers=0):
    net.bert.embeddings.requires_grad_(False)

    if getattr(net.bert, "pooler", None) is not None:
        net.bert.pooler.requires_grad_(False)

    if top_layers:
        blocks = net.bert.encoder.layer

        if not 1 <= top_layers <= len(blocks):
            raise ValueError("Invalid number of trainable layers")
        
        for layer in blocks[:-top_layers]:
            layer.requires_grad_(False)


def probabilities(z, logits):
    """Return one probability per occurrence, with NaN outside the scored split."""
    out = np.full(len(logits), np.nan, np.float32)

    if not len(logits):
        return out
    owners = z["owners"]
    bounds = np.r_[0, np.flatnonzero(np.diff(owners)) + 1, len(owners)]

    for a, b in zip(bounds[:-1], bounds[1:]):
        x = logits[a:b]

        if np.isnan(x).all():
            continue

        if not np.isfinite(x).all():
            raise ValueError("Missing or non-finite logits inside one dialogue")
        _, inverse = np.unique(z["spans"][a:b], return_inverse=True)
        scores = np.full(inverse.max() + 1, -np.inf)
        np.maximum.at(scores, inverse, x)
        shift = max(0., scores.max())
        exp = np.exp(scores - shift)
        out[a:b] = (exp / (np.exp(-shift) + exp.sum()))[inverse]

    return out


def load_checkpoint(root, fold):
    """Local or Kaggle single-file weights and split repository checkpoints."""
    from safetensors.torch import load_file, load
    path = root / f"fold{fold}.safetensors"

    if path.is_file():
        return load_file(path)
    import hashlib

    manifest = json.loads((root / "shards.json").read_text())[path.name]
    data = b"".join((root / f"{path.name}.{i:02}").read_bytes()
                    for i in range(manifest["count"]))
    
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {path.name}")
    
    return load(data)


def predict(rows, layout, root):
    cfg = json.loads((root / "config.json").read_text())
    source, revision = cfg["base"], cfg["revision"]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    z, chunks = encode(rows, tokenizer, cfg["max_len"])

    if not all(np.array_equal(z[k], layout[k]) for k in ("owners", "spans")):
        raise ValueError("Different candidate layout")
    
    net = PriceNet(source, revision)
    configure(net, cfg["top_layers"])
    expected = {k for k, p in net.named_parameters() if p.requires_grad}
    scores = np.zeros(len(z["owners"]), np.float32)

    for fold in range(5):
        print(f"{root.name}  {fold+1}/5", flush=True)
        state = load_checkpoint(root, fold)

        if set(state) != expected:
            raise ValueError("Checkpoint does not match the model")
        net.load_state_dict(state, strict=False)
        scores += score(net, chunks, range(len(chunks)), len(scores), 32,
                        torch.device("cpu"), z if cfg["listwise"] else None)
        
    return scores / 5
