"""Compound prices and conversation-level features."""
import re
from decimal import Decimal
from .data import mask
from .offers import extract
from .offers import Candidate
from .model_features import normalize, make
from .context import events

MIXED = re.compile(
    r"(?<![\w.,])(?:(?P<n>\d{1,2})\s*(?:млн\.?|миллиона?|мил|м|лям[аов]*)|миллион|лям)"
    r"\s*(?P<tail>\d{3})(?:[. ]000)?(?:[ \t]*(?:тыс\.?|тысяч|т\.?р\.?|т)(?!\w))?"
    r"(?:[ \t]*(?:рублей|руб|₽|р)(?!\w))?(?!\d)", re.I)
RENT = re.compile(r"(?:[ \t]*/[ \t]*мес(?:яц)?\b|\+[ \t]*(?:ку|жку|коммуналка|сч[её]тчики)\b)", re.I)
END_DOT = re.compile(r"(?:млн|мил|тыс|т)\.\s*руб$|т\.\s*р$", re.I)
UNIT = re.compile(r"^\s*(?:[²³]|сот(?:ок|к[аиу])\b|градус|класс|литр|[ксм]м\b|м[²³]|кв\.?|кг|час|куб|метр|минут|процент|штук|человек|лет\b|дней\b|км\b|года?\b|%)")
DIM = re.compile(r"\d\s*[*хx×]\s*\d")
HOURS = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3])\s*(?::|\.\s+)\s*[0-5]\d(?!\d)")
NEG = re.compile(r"не (?:готов|потян|могу|возьму|надо|хочу|куплю)|дорог(?:о|овато)|много для|дороговиз|перебор|не вариант|слишком")
PAST = re.compile(r"наш[её]л|нашла|продан[ао]?|уехал[ао]?|купил[аи]?|брал[аи]?|продал[аи]?|взял[аи]?|заказал[аи]?|обошл[ао]сь|предложили|посчитал[аи]?|уже (?:куп|наш|забр|уех)")
OFFER = re.compile(r"предлагаю|заберу|за[ ]*0|устроит|бюджет|дам\b|рассчитыв|предложить|рассмотр|можно|куплю|хотел|сделаете|готов|продад|сдадите|отдад|возможн|договор|могу|арендов|потолок|крайн")
DETAIL = re.compile(r"размер|температур|градус|сантиметр|ширин|высот|диаметр|класс|длин[ау]|возраст|метраж|площад|во сколько|на какое время|вес|сколько вас|по времени|объем|количество|записать|дата|пробег")
BUYBACK = re.compile(r"выкуп|возьм[её]те|прод(?:ам|аю|ать)|цена выкупа|сколько дадите|сколько предложите|принимаете|на запчасти|купите у меня|вы покупаете|забер[её]те")
TRADE = re.compile(r"торг|уступ|бюджет|скид|предлож|сниз|подвин|крайн|последн.{0,6}цен|догов|отдад|сброс")
QUEST = re.compile(r"сколько хотите|желаемая цен|на какую сумму|какой бюджет|ваша цена|сколько дадите|сколько готовы")
PRICE = re.compile(r"тыс|руб|₽|[0-9]\s*[трк]\b|млн|лям|миллион")


def extended(row):
    """Replace overlapping components of compound prices, preserving all original offsets."""
    sides = extract(row)

    for i, (side, raw) in enumerate(row.messages):
        if not re.search(r"\d", raw):
            continue
        chunk = mask(raw)
        items = sides[int(side)]

        if row.vertical in ("Realty", "Transport", "Goods"):
            for m in MIXED.finditer(chunk):
                items[:] = [c for c in items if c.message != i or c.end <= m.start() or c.start >= m.end()]
                value = int(m["n"] or 1) * 1_000_000 + int(m["tail"]) * 1000
                items.append(Candidate(raw[m.start():m.end()], Decimal(value), i, *m.span()))

        for j, c in enumerate(items):
            if c.message != i:
                continue
            b = c.end
            m = RENT.match(chunk, b) if row.vertical == "Realty" else None
            if m:
                b = m.end()
            elif chunk[b:b + 1] == "." and END_DOT.search(c.text):
                b += 1
            if b > c.end:
                items[j] = Candidate(raw[c.start:b], c.value, i, c.start, b)

    for items in sides:
        items.sort(key=lambda c:(c.message, c.start))

    return sides


def has(pattern, text):
    return int(bool(pattern.search(text)))


def equivalent(a, b):
    if not a or not b:
        return False
    return a == b or (max(a, b) == 1000 * min(a, b) and min(a, b) >= 2)


def zone(row, buyers, sellers, texts, c, k):
    i = c.message
    raw = row.messages[i][1]
    msg = raw.lower().replace("ё", "е")
    l, r = msg[:c.start], msg[c.end:]
    nearby = l[-36:] + " @ " + r[:36]
    around = [t for j, t in enumerate(texts) if i - 4 <= j < i and row.messages[j][0]]
    before = " ".join(around)
    whole = " ".join(texts)
    btext = " ".join(t for j, t in enumerate(texts) if not row.messages[j][0])
    after = " ".join(texts[i + 1:i + 5])
    first = " ".join(texts[:3])
    lo = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:-|–|—|до)\s*$", l)
    hi = re.match(r"\s*[-–—]\s*\d", r)
    peers = [d for d in buyers if d != c and equivalent(d.value, c.value)]
    same_before = [d for d in peers if (d.message, d.start) < (i, c.start)]
    seller_prior = [d for d in sellers if d.message < i]
    seller_after = [d for d in sellers if d.message > i]
    raw_window = msg[max(c.start - 8, 0):c.end + 8]

    flags = dict(
        measurement=has(UNIT, r), 
        dimension=has(DIM, raw_window),
        time_written=has(HOURS, raw_window), 
        requested_detail=has(DETAIL, before),
        has_units_before=has(DETAIL, whole), 
        detail_after=has(DETAIL, after),
        seller_asked_price=has(QUEST, before), 
        seller_question=has(QUEST, whole),
        neg_right=has(NEG, r[:32]), 
        neg_left=has(NEG, l[-28:]),
        past_left=has(PAST, l[-40:]), 
        past_right=has(PAST, r[:32]),
        past_conversation=has(PAST, btext), 
        historic_sentence=has(PAST, msg),
        offer_left=has(OFFER, l[-35:]), 
        offer_right=has(OFFER, r[:35]),
        transfer=has(BUYBACK, whole), 
        initial_transfer=has(BUYBACK, first), 
        buyer_transfer=has(BUYBACK, btext),
        trade_any=has(TRADE, whole), trade_buyer=has(TRADE, btext), 
        trade_later=has(TRADE, after),
        range_end=int(bool(lo)), 
        range_start=int(bool(hi)), 
        range_offer=int(bool(lo) and has(OFFER, msg)),
        range_unit=int(bool(lo) and has(UNIT, r)), 
        has_seller_quote=has(PRICE, before),
        repeats_equiv=len(peers), 
        prior_equiv=len(same_before),
        matched_seller=any(equivalent(c.value, d.value) for d in seller_prior),
        matches_next=any(equivalent(c.value, d.value) for d in seller_after),
        caller_currency=has(PRICE, nearby), 
        explicit_currency=has(PRICE, c.text.lower()),
        mentions_sale=has(PAST, first), repeated_seller=any(c.text == d.text for d in seller_prior),
        question_only=bool(re.fullmatch(r"[\s?!.]*", l + r) and '?' in r),
        fee=bool(re.search(r"сниз|скин|скид|уступ|доплат|плюс|доставк|хотя бы на|даже на", l[-25:])),
        n_after=sum(not side for side, _ in row.messages[i + 1:]),
        relevant_later=sum(has(OFFER, t) for t in texts[i + 1:]),
        price_mentions=sum(has(PRICE, t) for t in texts),
        before_money=sum(has(PRICE, t) for t in texts[:i]),
        order_more=sum(d.value > c.value for d in buyers[k + 1:]),
        order_less=sum(d.value < c.value for d in buyers[:k]),
    )

    return list(flags.values())


def record(row):
    items = extended(row)
    buyers, sellers = items
    if not buyers:
        return
    texts = [normalize(t) for _, t in row.messages]

    def cached(_):
        return items
    
    for k, (a, b) in enumerate(zip(make(row, cached), events(row, cached), strict=True)):
        c, left, both, features = a
        assert c == b[0]
        yield c, left, both, tuple(features.values()), b[1], zone(row, buyers, sellers, texts, c, k)
