import argparse, pickle, json
from sklearn.metrics import classification_report, confusion_matrix
from io_utils import read_conll
from features import sent2features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--use-spacy-pos', action='store_true')
    args = ap.parse_args()

    with open(args.model, 'rb') as f:
        pack = pickle.load(f)
    dv, clf = pack['dv'], pack['clf']

    # Optional spaCy POS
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

    sents = read_conll(args.test)
    X_dict, y_true = [], []
    for tokens, tags in sents:
        feats = sent2features(tokens, pos_for(tokens))
        X_dict.extend(feats)
        y_true.extend(tags)

    X = dv.transform(X_dict)
    y_pred = clf.predict(X)

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    out = {
        "metrics": report,
        "confusion_matrix": cm
    }
    with open(args.report, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('Wrote report to', args.report)

if __name__ == '__main__':
    main()
