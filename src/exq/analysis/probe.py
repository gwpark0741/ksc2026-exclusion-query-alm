"""Linear probes on answer-position hidden states: target-absent (1) vs clean audible (0) tracks.

Video-grouped 5-fold cross-validation (GroupKFold on clip_id). In every outer fold: standardize,
PCA to 64 dimensions (fit on the training fold), L2 logistic regression with C in {0.01, 0.1, 1}
chosen by an inner grouped 3-fold AUROC. 20 label permutations give a chance level. The output
AUROC uses the model's own probability on the same tracks.
"""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ..common import BOOTSTRAP_SEED, save

CS = [.01, .1, 1.]
SEED = 20261019


def folds(groups, n):
    result = list(GroupKFold(n_splits=n).split(np.zeros(len(groups)), groups=groups))
    for train, test in result:
        assert not set(groups[train]) & set(groups[test])
    return result


def transform(x, train, test):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    a = scaler.fit_transform(x[train].astype('float64'))
    b = scaler.transform(x[test].astype('float64'))
    if x.shape[1] >= 64:
        pca = PCA(n_components=64, svd_solver='randomized', random_state=SEED)
        a = pca.fit_transform(a)
        b = pca.transform(b)
    return a, b


def classifier(x, y, c):
    return LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=2000, tol=1e-4).fit(x, y)


def weighted_auc(y, scores, weights):
    """Vectorized weighted AUROC with ties, for the cluster bootstrap."""
    order = np.argsort(scores, kind='stable')
    yy, ss, ww = y[order], scores[order], weights[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    pos = np.add.reduceat(ww * yy, starts, axis=1)
    neg = np.add.reduceat(ww * (1 - yy), starts, axis=1)
    denom = pos.sum(1) * neg.sum(1)
    numer = (pos * (np.cumsum(neg, axis=1) - neg / 2)).sum(1)
    return np.divide(numer, denom, out=np.full(len(denom), np.nan), where=denom > 0)


def ci(y, scores, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    n = inverse.max() + 1
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for start in range(0, 2000, 64):
        count = min(64, 2000 - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=count)[:, inverse]
        values.extend(weighted_auc(y, scores, weights).tolist())
    values = np.asarray(values)
    return np.percentile(values[np.isfinite(values)], [2.5, 97.5]).tolist()


def nested_predictions(x, y, groups):
    """Row 0: true labels; rows 1-20: permuted labels. C is selected again for every row."""
    outer = folds(groups, 5)
    predictions = np.full((21, len(y)), np.nan)
    evaluation_y = np.tile(y, (21, 1))
    for rep in range(20):
        evaluation_y[rep + 1] = np.random.default_rng(SEED + rep).permutation(y)
    chosen = []
    for train, test in outer:
        prepared = []
        for a, b in folds(groups[train], 3):
            aa, bb = transform(x, train[a], train[b])
            prepared.append((a, b, aa, bb))
        aa, bb = transform(x, train, test)
        fold_choices = []
        for rep in range(21):
            target = evaluation_y[rep, train].copy()
            c_scores = []
            for c in CS:
                scores = [roc_auc_score(target[b], classifier(xa, target[a], c).decision_function(xb))
                          for a, b, xa, xb in prepared]
                c_scores.append(np.mean(scores))
            c = CS[int(np.argmax(c_scores))]
            predictions[rep, test] = classifier(aa, target, c).predict_proba(bb)[:, 1]
            fold_choices.append(c)
        chosen.append(fold_choices)
    return predictions, evaluation_y, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('features', type=Path, help='.npz from exq.analysis.extract_hidden')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    threadpool_limits(limits=1)
    warnings.filterwarnings('error', category=ConvergenceWarning)
    data = np.load(args.features)
    y, groups, output = data['label'], data['clip_id'], data['bf16_p']
    result = dict(n=len(y), positive=int(y.sum()), groups=len(np.unique(groups)),
                  output_auroc=float(roc_auc_score(y, output)), output_auroc_fp32_z=float(roc_auc_score(y, data['fp32_z'])),
                  layers={})
    for key in sorted((k for k in data.files if k.startswith('ans_')), key=lambda k: int(k[4:])):
        predictions, yy, choices = nested_predictions(data[key], y, groups)
        chance = [float(roc_auc_score(a, b)) for a, b in zip(yy[1:], predictions[1:])]
        result['layers'][key] = dict(auroc=float(roc_auc_score(yy[0], predictions[0])), ci95=ci(yy[0], predictions[0], groups),
                                     chance_mean=float(np.mean(chance)), chance_p95=float(np.percentile(chance, 95)),
                                     selected_C=choices)
        print(json.dumps({key: result['layers'][key]['auroc']}), flush=True)
    result['best_layer'] = max(result['layers'], key=lambda k: result['layers'][k]['auroc'])
    save(args.out, result)


if __name__ == '__main__':
    main()
