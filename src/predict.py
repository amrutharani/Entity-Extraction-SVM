import argparse, pickle
from io_utils import read_raw
from features import sent2features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--use-spacy-pos', action='store_true')
    args = ap.parse_args()

    with open(args.model, 'rb') as f:
        pack = pickle.load(f)
    dv, clf = pack['dv'], pack['clf']

    nlp = None
    if args.use_spacy_pos:
        try:
            import spacy
            nlp = spacy.load('en_core_web_sm')
        except Exception as e:
            print('spaCy not available; continuing without POS. Error:', e)

    def pos_for(tokens):
        if nlp is None:
            return None
        doc = nlp(' '.join(tokens))
        return [t.pos_ for t in doc]

    sents = read_raw(args.input)
    with open(args.output, 'w', encoding='utf-8') as out:
        for tokens in sents:
            feats = sent2features(tokens, pos_for(tokens))
            X = dv.transform(feats)
            preds = clf.predict(X)
            for t, y in zip(tokens, preds):
                out.write(f"{t}\t{y}\n")
            out.write("\n")
    print('Wrote predictions to', args.output)

if __name__ == '__main__':
    main()
