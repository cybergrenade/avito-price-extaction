"""Only dialogue content is used as input. Each candidate gets two context windows."""
from collections import Counter
import math
import re
from .data import VERTICALS, mask
from .offers import extract

MONEY = re.compile(r"₽|руб|[рp]($|\.)|доллар|[$€]")
MULT = re.compile(r"тыс|тыщ|мл|мил|лям|[ткkmм]\.?($|р)")
UNITS = re.compile(r"^\s*(?:[²³]|[хx×:/]|-[йяе]|й\b|го\b|ый|ая|ого|лет|год|г\.|км|мм|см|м[²³]|метр|кв|соток|эт[а.]|куб|кг|шт|штук|час|минут|дн|раз|чел|комн|класс|месяц|сотк|двер|литр|%)")
INTENT = re.compile(r"заб[еи]|купл|выкуп|бюджет|предлаг|предлож|готов|воз[ьм]|взя[лт]|рассчит|макс|отда[штёе]|устроит|рассмотр|соглас|получится|интересно|налич|прямо сейчас|дороговато|сможете")
NON = re.compile(r"доставк|скидк|сброс|скин|доплат|обмен|пересылк|дорог[оая]|кредит|комисси|переплат")
MEASURE = re.compile(r"площад|размер|длина|диаметр|ширин|высот|этаж|класс|объем|объём|вес|сколько (?:штук|человек|лет)|когда|дат[ау]|во сколько|запис|адрес|квадрат|метраж|года|пробег")
PRICE_Q = re.compile(r"бюджет|сколько дадите|сумм|вариант|ваша цена|цен[ау]|готовы|предлаг|хотите|рассчит|предлож|сколько хотите|за сколько")
REPLY = re.compile(r"нет|мал[оа]|за эти|смешно|не отдам|дешев|устраив|торг|отдам|соглас|дороже|ниже|миним|низк|предлож|спасибо|не готов|не интересно")
NORMAL = re.compile(r"\s+")


def normalize(text):
    return NORMAL.sub(" ", re.sub(r"\d+", "0", mask(text).lower().replace("ё", "е"))).strip()


def nearest_ratio(value, others):

    if not value or not others:
        return -9., -9.
    
    d = [math.log10(value / v) for v in others if v > 0]
    return (min(d, key=abs), min(abs(x - 3 * round(x / 3)) for x in d)) if d else (-9., -9.)


def make(row, extractor=extract):

    buyers, sellers = extractor(row)
    if not buyers:
        return
    
    msgs = row.messages
    texts = [normalize(t) for side, t in msgs]
    vals = [float(c.value) for c in buyers]
    sv = [float(c.value) for c in sellers]
    per_msg = Counter(c.message for c in buyers)
    repeats = Counter(c.text for c in buyers)

    for k, c in enumerate(buyers):
        i = c.message
        msg = msgs[i][1]
        l, r = normalize(msg[:c.start]), normalize(msg[c.end:])
        t = c.text.lower()
        v = vals[k]
        other = vals[:k] + vals[k + 1:]
        earlier = [v2 for v2, s in zip(sv, sellers) if s.message < i]
        prev = next((texts[j] for j in range(i - 1, -1, -1) if msgs[j][0]), "")
        nxt = next((texts[j] for j in range(i + 1, len(msgs)) if msgs[j][0]), "")
        pre = texts[i - 1] if i else ""
        post = texts[i + 1] if i + 1 < len(msgs) else ""

        # Mark both boundaries. Distinguish an isolated number from one inside a sentence.
        local = ("^" + l)[-42:] + " @ " + (r + "$")[:42]
        surround = ("<" + prev[-62:] + " | " + local + " >" + nxt[:62])

        if i and not msgs[i - 1][0]:
            surround += " b" + pre[-35:]

        if i + 1 < len(msgs) and not msgs[i + 1][0]:
            surround += " f" + post[:35]

        digits = re.sub(r"\D", "", t)
        unit = UNITS.search(r)
        context = l[-55:] + " @ " + r[:55]

        f = dict(
            **{name:row.vertical == name for name in VERTICALS},
            value=math.log1p(v), length=len(t), ndigit=len(digits), words=not digits,
            currency=bool(MONEY.search(t)), multiplier=bool(MULT.search(t)),
            spaces=" " in t, comma="," in t, dot="." in t, trailing=len(digits) - len(digits.rstrip("0")),
            is_year=1950 <= v <= 2030, small=v < 32, scale_m=t.endswith("м"),
            number_count=len(buyers), count_here=per_msg[i], seller_count=len(sellers),
            messages=len(msgs), msg_length=len(msg), first_msg=i == 0, index=i, remaining=len(msgs) - 1 - i,
            position=k, left_count=len(l), right_count=len(r), last=len(buyers) - 1 - k,
            max_value=v == max(vals), greater=sum(x > v for x in vals), repeated=repeats[c.text],
            earlier_max=max(vals[:k], default=-1), higher_than_earlier=v > max(vals[:k], default=-1),
            max_other=max(other, default=-1), seller_prior=len(earlier), seller_same=v in sv,
            prior_same=v in earlier, prior_higher=bool(earlier and v < earlier[-1]),
            solo=not (l or r), question="?" in r, starts_q=r.startswith("?"),
            left_za=bool(re.search(r"\bза\s*$", l)), left_do=bool(re.search(r"\bдо\s*$", l)),
            money_left=bool(re.search(r"бюджет|макс|цен[ау]|предлож|готов|хотя бы", l[-24:])),
            intent=bool(INTENT.search(context)), other_cost=bool(NON.search(context)),
            unit=bool(unit), measure=bool(MEASURE.search(context)),
            prev_measure=bool(MEASURE.search(prev)), prev_ask=bool(PRICE_Q.search(prev)),
            offer_around=bool(INTENT.search(pre + " " + post)), reply=bool(REPLY.search(nxt)),
            next_number="0" in nxt, previous_number="0" in prev, prev_q="?" in prev,
            adj_left=bool(c.start and msg[c.start - 1].isalnum()),
            adj_right=bool(c.end < len(msg) and msg[c.end].isalnum()),
            time=bool(re.search(r"0[:./-]$", l) or re.match(r"[:./-]0", r)),
            template="вот подробности" in texts[i] or "·" in msg,
        )

        for name, numbers in (("seller", sv), ("prior", earlier[-1:]), ("buyer", other)):
            f[name + "_ratio"], f[name + "_scale_diff"] = nearest_ratio(v, numbers)
            
        yield c, local, surround, f
