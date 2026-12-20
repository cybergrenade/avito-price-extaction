"""Candidate generation. Preserve offsets and the original spelling."""
import re
from decimal import Decimal
from .data import mask
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    text: str
    value: Decimal
    message: int
    start: int
    end: int


def amount(m):

    num = re.sub(r"\s+", "", m["num"])
    parts = re.split("[.,]", num)

    if len(parts) == 1 or all(len(p) == 3 for p in parts[1:]):
        num = "".join(parts)
    else:
        num = "".join(parts[:-1]) + "." + parts[-1]

    scale = (m["scale"] or "").lower()
    factor = 1_000_000 if scale.startswith(("м", "m", "лям")) else 1000 if scale else 1

    return Decimal(num) * factor


S = r"[ \t\u00a0\u202f]"

SUFFIX = r"млн|миллион(?:а|ов)?|лям(?:а|ов)?|мил|мл|тыс(?:яч(?:и|у|а)?)?|тыщ(?:и|у|а)?|т\.?р|[ткkmм]"

UNIT = r"руб(?:лей|ля|ль)?|[рp]|₽|€|\$|рэ"

PAT = re.compile(
    rf"(?P<num>\d{{1,3}}(?:{S}+\d{{3}})+(?!\d)|\d+(?:[.,'’]\d+)*)"
    rf"(?:{S}*(?P<scale>т\.{S}*р\.?|{SUFFIX})(?![а-яa-z²³])"
    rf"(?:\.?{S}*(?:{UNIT})(?![а-яa-z]))?|{S}*(?:{UNIT})(?![а-яa-z]))?", re.I)

PREFIX = re.compile(r"(?:\bмил|\bтысяч)\s+$", re.I)

WORDS = re.compile(
    r"(?<!\w)(?:(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"двадцать|тридцать|сорок|пятьдесят|сто|двести|триста|пятьсот|семьсот)\s+)?"
    r"(?:миллион(?:а|ов)?|мильон|милион|полмиллиона|тысячу|тысяча|тысячи|тысяч|тыщу|"
    r"лям|сотку|полтинник|десятку|полтора|триста|пятьсот|тр[её]хсот|пять|шесть|три)"
    r"(?:\s+(?:двести|триста|четыреста|восемьсот|тридцать|пятьдесят))?"
    r"(?:\s+(?:рублей|руб|рубля|₽))?(?!\w)", re.I)


def number(m):
    # Normalize apostrophes before parsing grouped digits.
    return amount({"num": re.sub("['’]", ".", m["num"]), "scale": m["scale"]})


def extract(row):
    """Emit buyer and seller candidates separately. Word-only amounts have unknown magnitude."""
    sides = ([], [])

    for i, (side, text) in enumerate(row.messages):
        clean = mask(text)
        target = sides[int(side)]
        occupied = []

        for m in PAT.finditer(clean):
            a, b = m.span()
            value = number(m)
            prefix = PREFIX.search(clean[:a])

            if prefix and not m["scale"] and not re.search(r"\d\s*$", clean[:prefix.start()]):
                a = prefix.start()
                value *= 1000 if prefix[0].lower().startswith("т") else 1_000_000
            occupied.append((a, b))
            target.append(Candidate(text[a:b], value, i, a, b))

        if not side:
            for m in WORDS.finditer(clean):
                if not any(a < m.end() and b > m.start() for a, b in occupied):
                    target.append(Candidate(m[0], Decimal(0), i, *m.span()))
    sides[0].sort(key=lambda c: (c.message, c.start))
    
    return sides
