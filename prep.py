import re, unicodedata
import pandas as pd

# shortcut: small hand-made teencode list; extend it from error analysis
TEEN = {"ko": "không", "kh": "không", "hok": "không", "kg": "không", "dc": "được", "đc": "được",
        "sp": "sản phẩm", "nv": "nhân viên", "bt": "bình thường", "mn": "mọi người", "vs": "với", "ok": "ổn", "oke": "ổn"}
ASPECTS = ["SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE", "STORAGE", "DESIGN", "PRICE", "GENERAL", "SER&ACC"]
SENT = ["Negative", "Neutral", "Positive"]


def clean(text):
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"(?<!\d)(?:\+84|0)(?:[ .-]?\d){9}(?!\d)", " ", t)   # phone numbers
    t = re.sub(r"([^\W\d])\1{2,}", r"\1", t)              # "quáááá" -> "quá"
    t = " ".join(t.split())
    t = re.sub(r"(?<!\d )\bk\b", "không", t)            # "6 k" is a quantity, not "không"
    return re.sub(r"\w+", lambda m: TEEN.get(m[0], m[0]), t)


def labels(raw):
    return dict(re.findall(r"\{([^#}]+)#(\w+)\}", str(raw)))


def overall(found):
    """Comment-level sentiment = majority of its aspect polarities; tie = Neutral; no aspect = None."""
    if not found:
        return None
    d = list(found.values()).count("Positive") - list(found.values()).count("Negative")
    return "Positive" if d > 0 else "Negative" if d < 0 else "Neutral"


def load(path):
    df = pd.read_csv(path)
    df["found"] = df.label.map(labels)
    df["sentiment"] = df.found.map(overall)
    return df


assert clean("Pin ko tốt quáááá http://a.b 0912345678") == "pin không tốt quá"
assert clean("Máy ko, pin ok. K mua, ram 6 k, giá 5k") == "máy không, pin ổn. không mua, ram 6 k, giá 5k"
assert clean("gọi 0912 345 678 hoặc +84912345678 nhé, giá 10.000.000") == "gọi hoặc nhé, giá 10.000.000"
assert overall(labels("{PRICE#Positive};{BATTERY#Negative};{OTHERS};")) == "Neutral"
