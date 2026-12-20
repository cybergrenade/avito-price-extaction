"""Text scores, numerical features and CatBoost for each occurrence."""
import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .extended import record


def matrix(rows):
    idx, spans, local, around, x, ext, full = [], [], [], [], [], [], []

    for i, r in enumerate(rows):
        for c, l, a, f, e, g in record(r):
            idx.append(i)
            spans.append(c.text)
            local.append(l)
            around.append(a)
            x.append(f)
            ext.append(e)
            full.append(g)

    return dict(owners=np.asarray(idx, dtype=int), spans=np.asarray(spans),
                features=np.asarray(x, np.float32), events=np.asarray(ext, np.float32),
                global_x=np.asarray(full, np.float32)), [local, around]


def text_matrix(texts):
    # Stateless hashing, document frequencies fitted on training rows inside each fold.
    return HashingVectorizer(analyzer="char", ngram_range=(2, 4), n_features=2**18,
                             norm=None, alternate_sign=False, dtype=np.float32).transform(texts)


def competition(owners, s):
    peak = np.full(owners.max() + 1, -100.)
    np.maximum.at(peak, owners, s)
    gap = s - peak[owners]
    second = np.full(len(peak), -100.)
    np.maximum.at(second, owners, np.where(gap < 0, s, -100.))

    return np.column_stack((gap, np.maximum(-10, second[owners]) - s))


def design(z, s):
    x = z["features"]
    owners = z["owners"]
    aux = np.column_stack([x, z["events"]])
    richer = np.column_stack([aux, s, competition(owners, s[:, 0]), competition(owners, s[:, 1])])

    return {"stack":np.column_stack([x, s]),
            "wide":np.column_stack([richer, z["global_x"]]),
            "wide_rules":np.column_stack([aux, z["global_x"]])}


def predict(z, text, root):
    n = len(z["owners"])
    parts = ("stack", "wide", "wide_rules")
    pred = {k: np.zeros(n) for k in parts}

    with threadpool_limits(limits=1):
        matrices = [text_matrix(t) for t in text]

        for m in matrices:
            np.log(m.data, out=m.data)
            m.data += 1

        for i in range(5):
            meta = np.zeros((n, 2), np.float32)

            for j, m in enumerate(matrices):
                with np.load(root / f"lr{i}_{j}.npz") as lr:
                    tx = normalize(m.multiply(lr["idf"]).tocsr(), copy=False)
                    meta[:, j] = tx @ lr["coef"] + float(lr["bias"])
            xx = design(z, meta)

            for part in parts:
                tree = CatBoostClassifier()
                tree.load_model(str(root / f"{part}{i}.cbm"))
                pred[part] += tree.predict_proba(xx[part], thread_count=4)[:, 1] * .2
    raw = .5 * pred["wide"] + .25 * pred["wide_rules"] + .25 * pred["stack"]
    # Physical measurements, dimensions, time and lower ends of ranges.
    unlikely = z["global_x"][:, [0, 1, 2, 23, 25]].max(1) > 0
    
    return (raw * np.where(unlikely, .04, 1.)).astype(np.float32)
