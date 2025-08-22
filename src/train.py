import argparse, os, pickle
from typing import List, Tuple
from collections import Counter
from tqdm import tqdm
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from features import sent2features
from io_utils import read_conll

def flatten(y_sents):
    return [y for ys in y_sents for y in ys]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--dev', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--use-spacy-pos', action='store_true')
    args = ap.parse_args()

    # Optional spaCy POS
    nlp = None
    if args.use_spacy_pos:
        try:
            import spacy
            nlp = spacy.load('en_core_web_sm')
        except Exception as e:
            print('spaCy not available or model missing; continuing without POS. Error:', e)
            nlp = None

    def pos_for(tokens):
        if nlp is None:
            return None
        doc = nlp(' '.join(tokens))
        return [t.pos_ for t in doc]

    train_sents = read_conll(args.train)
    dev_sents = read_conll(args.dev)

    X_train_dict, y_train = [], []
    for tokens, tags in tqdm(train_sents, desc='featurize train'):
        pos = pos_for(tokens)
        feats = sent2features(tokens, pos)
        X_train_dict.extend(feats)
        y_train.extend(tags)

    X_dev_dict, y_dev = [], []
    for tokens, tags in tqdm(dev_sents, desc='featurize dev'):
        pos = pos_for(tokens)
        feats = sent2features(tokens, pos)
        X_dev_dict.extend(feats)
        y_dev.extend(tags)

    dv = DictVectorizer(sparse=True)
    X_train = dv.fit_transform(X_train_dict)
    X_dev = dv.transform(X_dev_dict)

    labels = sorted(set(y_train) | set(y_dev))
    class_wts = compute_class_weight('balanced', classes=np.array(labels), y=np.array(y_train))
    cw = {lab: w for lab, w in zip(labels, class_wts)}

    svm = LinearSVC(class_weight=cw, dual=False)
    clf = CalibratedClassifierCV(svm)

    clf.fit(X_train, y_train)
    acc = clf.score(X_dev, y_dev)
    print(f'Dev accuracy: {acc:.4f} (len={len(y_dev)})')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump({'dv': dv, 'clf': clf, 'labels': labels}, f)
    print('Saved model to', args.out)

if __name__ == '__main__':
    main()
