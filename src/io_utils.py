from typing import List, Tuple

def read_conll(path: str) -> List[Tuple[list, list]]:
    sents = []
    tokens, tags = [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sents.append((tokens, tags))
                tokens, tags = [], []
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Bad line (need token tag): {line}")
            tok, tag = parts[0], parts[-1]
            tokens.append(tok)
            tags.append(tag)
    if tokens:
        sents.append((tokens, tags))
    return sents

def read_raw(path: str) -> List[list]:
    sents, cur = [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    sents.append(cur)
                    cur = []
            else:
                cur.append(line)
    if cur:
        sents.append(cur)
    return sents
