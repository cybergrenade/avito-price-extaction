import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
NOISE = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")


def mask(text):
    """Отмечаем технические коды без изменения индексов исходной строки."""
    return NOISE.sub(lambda m: "·" * len(m[0]), text)


@dataclass(frozen=True)
class Chat:
    id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None

    @ property
    def buyer(self):
        return tuple(text for side, text in self.messages if not side)


def read_split(directory, split):

    rows = []
    with (Path(directory) / f"{split}.csv").open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        expected = {"chat_id", "vertical", "payload"}

        if split != "test":
            expected.add("target")

        if set(reader.fieldnames or []) != expected:
            raise ValueError(f"{split}: {reader.fieldnames}")
        
        for n, r in enumerate(reader, 2):
            messages = json.loads(r["payload"])

            if not (isinstance(messages, list) and messages and all(
                    type(m["side"]) is bool and isinstance(m["text"], str) for m in messages)
                    and r["chat_id"] and r["vertical"] in VERTICALS
                    and (split == "test" or r["target"].strip())):
                raise ValueError(f"{split}: некорректная запись {n}")
            
            rows.append(Chat(r["chat_id"], r["vertical"],
                             tuple((m["side"], m["text"]) for m in messages), r.get("target")))
            
    if len(set(r.id for r in rows)) != len(rows):
        raise ValueError(f"{split}: повторные chat_id")
    
    return rows


def save(rows, preds, destination):

    rows, preds = list(rows), list(preds)
    if len({r.id for r in rows}) != len(rows) or not rows:
        raise ValueError("Нужны уникальные chat_id и непустой test")
    
    pairs = []
    for r, pred in zip(rows, preds, strict=True):
        if not pred.strip() or (pred != NONE and not any(pred in t for t in r.buyer)):
            raise ValueError("Прогноз не найден в сообщениях покупателя")
        pairs.append([r.id, pred])

    path = Path(destination)
    path.parent.mkdir(exist_ok=True, parents=True)
    header = ["chat_id", "target_price"]

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(pairs)

    with path.open(encoding="utf-8", newline="") as stream:
        if list(csv.reader(stream)) != [header, *pairs]:
            raise RuntimeError("Ошибка контрольного чтения CSV")
        
    print(f"{path} — {len(pairs)} строк, проверка пройдена")


def counts(target, prediction):

    if target is None or not prediction.strip():
        raise ValueError("Для оценки нужны разметка и непустой прогноз")
    
    return int(prediction != NONE), int(target != NONE), int(target == prediction != NONE)


def f1(p, t, c):
    return 2 * c / (p + t) if p + t else 0.0


def score(rows, predictions):

    totals = {v: [0, 0, 0] for v in VERTICALS}
    for r, pred in zip(rows, predictions, strict=True):
        a = totals[r.vertical]
        for j, k in enumerate(counts(r.target, pred)):
            a[j] += k

    if any(t == 0 for p, t, c in totals.values()):
        raise ValueError("Нужны цены в каждой вертикали")
    
    result = {v: f1(*a) for v, a in totals.items()}
    result["macro"] = sum(result.values()) / len(result)
    return result
