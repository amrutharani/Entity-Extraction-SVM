import re
from typing import Dict, List, Tuple

def word_shape(token: str) -> str:
    # Xx for capitalized letters, x for lowercase, d for digits, other as .
    shape = []
    for ch in token:
        if ch.isupper():
            shape.append('X')
        elif ch.islower():
            shape.append('x')
        elif ch.isdigit():
            shape.append('d')
        else:
            shape.append('.')
    # compress repeats
    comp = []
    for c in shape:
        if not comp or comp[-1] != c:
            comp.append(c)
    return ''.join(comp)

def token_features(sent_tokens: List[str], i: int, pos_tags: List[str] = None) -> Dict[str, str]:
    t = sent_tokens[i]
    feats = {
        "bias": "1",
        "token.lower": t.lower(),
        "is_capitalized": str(t[:1].isupper()),
        "is_all_caps": str(t.isupper()),
        "is_all_lower": str(t.islower()),
        "is_numeric": str(t.replace('.', '', 1).isdigit()),
        "prefix2": t[:2],
        "prefix3": t[:3],
        "prefix4": t[:4],
        "suffix2": t[-2:],
        "suffix3": t[-3:],
        "suffix4": t[-4:],
        "shape": word_shape(t),
    }
    # optional POS
    if pos_tags is not None:
        feats["pos"] = pos_tags[i]

    # context window
    for off in [-2, -1, 1, 2]:
        j = i + off
        key = f"ctx{off}="
        if 0 <= j < len(sent_tokens):
            c = sent_tokens[j]
            feats[key + "lower"] = c.lower()
            feats[key + "shape"] = word_shape(c)
        else:
            feats[key + "BOS/EOS"] = "1"
    return feats

def sent2features(tokens: List[str], pos_tags: List[str] = None) -> List[Dict[str, str]]:
    return [token_features(tokens, i, pos_tags) for i in range(len(tokens))]
