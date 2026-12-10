"""
Train a deep selector on the windows (MODEL_SELECTION_PLAN.md, M4/M7) and write its per-series predictions.
Training follows 3-MSAD train_deep_model.py: Adam (lr 1e-5), class-weighted cross-entropy (balanced weights over the
classes present in train), batch 128, 30 epochs, keep the epoch with the best window accuracy on val, early stop when
val accuracy has not improved by 0.001 for 20 epochs. Differences: the fixed split of build_labels.py (val is never
the test set) and fixed seeds.

    python 4_model_selection/train_deep.py --model convnet --window-size 32 --label AVUSI-k5-w10-M50-L64
    python 4_model_selection/train_deep.py ... --train-subset d5_AE-EncDec-HBOS-RBF-TranAD_eps0.01   # fewer classes

Without a val set (a train subset that pooled the val series in, e.g. d10_all_eps0_cap60_train-val) every epoch is
trained and the last one is kept.

--train-subset <name> (from extract_train_subset.py): the classes are that subset's detectors, training uses only its
series and labels (near-ties dropped, maybe undersampled), and val/test series are relabelled as the argmax among those
detectors (no series dropped). The prediction files keep one vote_/prob_ column per base detector (0 for the others),
so evaluate_selection.py and evaluate_combination.py work unchanged.

Inputs: results/settings_six/model_selection/split.csv, 4_model_selection/data/settings_six/windows_w<w>.npz
Outputs:
    4_model_selection/data/settings_six/weights/<model>_w<w>_<label>.pt               best state_dict (gitignored)
    results/settings_six/model_selection/training/<model>_w<w>_<label>.csv            one row per epoch
    results/settings_six/model_selection/predictions/<model>_w<w>_<label>.csv         per series (all sets):
        vote_<det>  share of the series' windows predicted as <det>;  prob_<det>  mean softmax probability
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTORS, OUTPUT_DIR, SELECTOR_LABELS, WINDOWS_DIR, windows_path, with_derived_labels  # noqa: E402
from models.convnet import ConvNet  # noqa: E402

MODELS = {
    'convnet': lambda d, w, n: ConvNet(original_length=w, num_blocks=5, kernel_size=3, padding=1, original_dim=d,
                                       num_classes=n),
}


def load_data(window_size, label):
    split = pd.read_csv(os.path.join(OUTPUT_DIR, 'split.csv'))
    data = np.load(windows_path(window_size))
    if list(data['series']) != split.series.tolist():
        raise ValueError('windows file and split.csv list different series: rerun make_windows.py')
    series_index = data['series_index']
    y = split[f'label_{label}_id'].to_numpy()[series_index]
    window_set = split.set.to_numpy()[series_index]
    return split, data['X'], y, window_set, series_index


def apply_train_subset(split, label, subset):
    """Classes, per-series label ids among them, and the train series to keep, for a train subset of
    extract_train_subset.py. Series of the subset are set 'train' (val series too, when the subset pooled them in:
    there is then no val set); train series outside the subset get set 'dropped'."""
    labels = pd.read_csv(os.path.join(OUTPUT_DIR, 'train_subsets', subset, label, 'labels.csv'))
    classes = [d for d in DETECTORS if f'{label}_{d}' in labels.columns]
    metrics = with_derived_labels(pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics.csv')))
    table = metrics.pivot(index='series', columns='algorithm', values=label).loc[split.series, classes]
    split = split.copy()
    split[f'label_{label}_id'] = table.to_numpy().argmax(1)  # argmax among the classes, every set
    in_subset = split.series.isin(labels.series)
    if split.loc[in_subset, 'set'].eq('test').any():
        raise ValueError(f'train subset {subset} contains test series')
    pooled_val = split.loc[in_subset, 'set'].eq('val').any()  # the subset drew from val too: no val set left
    split.loc[split.set.isin(['train', 'val'] if pooled_val else ['train']) & ~in_subset, 'set'] = 'dropped'
    split.loc[in_subset, 'set'] = 'train'
    given = labels.set_index('series').label_id
    assert (split.loc[in_subset, f'label_{label}_id'].to_numpy() == given.loc[split.series[in_subset]].to_numpy()).all()
    return split, classes


def class_weights(y, n_classes, mode='balanced'):
    """Cross-entropy class weights. balanced: as 3-MSAD (n / (n_classes * count) for the classes present in y, 1 for
    absent ones); sqrt: the square root of those; none: all 1."""
    weights = np.ones(n_classes, dtype=np.float32)
    if mode != 'none':
        present = np.unique(y)
        weights[present] = compute_class_weight('balanced', classes=present, y=y)
        if mode == 'sqrt':
            weights[present] = np.sqrt(weights[present])
    return torch.tensor(weights)


@torch.no_grad()
def predict_proba(model, X, device, batch_size=4096):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + batch_size]).to(device)), dim=1).cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out)


def series_predictions(proba, series_index, split, classes=None):
    """Per series: share of windows voting for each detector and mean probability. classes: the detectors of
    proba's columns when they are not all of DETECTORS (the others get 0)."""
    n = len(DETECTORS)
    if classes is not None:
        full = np.zeros((len(proba), n), dtype=proba.dtype)
        full[:, [DETECTORS.index(c) for c in classes]] = proba
        proba = full
    votes = np.zeros((len(split), n))
    np.add.at(votes, (series_index, proba.argmax(1)), 1)
    probs = np.zeros((len(split), n))
    np.add.at(probs, series_index, proba)
    counts = np.maximum(np.bincount(series_index, minlength=len(split)), 1)[:, None]  # 1: series without windows here
    out = split[['series', 'set']].copy()
    out['n_windows'] = counts[:, 0]
    for i, det in enumerate(DETECTORS):
        out[f'vote_{det}'] = votes[:, i] / counts[:, 0]
    for i, det in enumerate(DETECTORS):
        out[f'prob_{det}'] = probs[:, i] / counts[:, 0]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=sorted(MODELS), required=True)
    p.add_argument('--window-size', type=int, required=True)
    p.add_argument('--label', choices=SELECTOR_LABELS, required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--class-weights', choices=['balanced', 'sqrt', 'none'], default='balanced')
    p.add_argument('--tag', default='', help='inserted in the output names: <model>_w<w>[_<tag>]_<label>')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-subset', help='a folder name under results/.../model_selection/train_subsets/')
    args = p.parse_args(argv)
    name = f'{args.model}_w{args.window_size}{"_" + args.tag if args.tag else ""}_{args.label}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    split, X, y, window_set, series_index = load_data(args.window_size, args.label)
    classes = None
    if args.train_subset:
        split, classes = apply_train_subset(split, args.label, args.train_subset)
        y = split[f'label_{args.label}_id'].to_numpy()[series_index]
        window_set = split.set.to_numpy()[series_index]
        print(f'train subset {args.train_subset}: classes {classes}, {(split.set == "train").sum()} train series')
    train, val = window_set == 'train', window_set == 'val'
    X_train, y_train = torch.from_numpy(X[train]), torch.from_numpy(y[train]).long()
    X_val, y_val = X[val], y[val]
    n_classes, d = len(classes or DETECTORS), X.shape[1]
    model = MODELS[args.model](d, args.window_size, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y[train], n_classes, args.class_weights).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f'{name}: class weights {args.class_weights}, lr {args.lr}; '
          f'{train.sum()} train / {val.sum()} val windows, d = {d}, device {device}, '
          f'{sum(p.numel() for p in model.parameters())} parameters')

    weights_dir = os.path.join(WINDOWS_DIR, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    weights_path = os.path.join(weights_dir, name + '.pt')
    generator = torch.Generator().manual_seed(args.seed)
    log, best_acc, best_epoch, since_best = [], -1.0, -1, 0
    val_series = split.set.to_numpy() == 'val'
    has_val = bool(val.any())
    if not has_val:
        print('no val set: training all epochs and keeping the last one')
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(X_train), generator=generator)
        total, correct, n = 0.0, 0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb, yb = X_train[idx].to(device), y_train[idx].to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(idx)
        if not has_val:
            log.append(dict(epoch=epoch, loss=total / n, acc=correct / n, seconds=time.time() - t0))
            print(f'epoch {epoch:2d}: loss {total / n:.4f} acc {correct / n:.3f} | {time.time() - t0:.0f}s', flush=True)
            best_acc, best_epoch = float('nan'), epoch
            torch.save(model.state_dict(), weights_path)
            continue
        proba = predict_proba(model, X_val, device)
        val_loss = criterion(torch.from_numpy(np.log(proba + 1e-12)).to(device),
                             torch.from_numpy(y_val).long().to(device)).item()
        val_acc = float((proba.argmax(1) == y_val).mean())
        preds = series_predictions(proba, series_index[val], split, classes)[val_series]
        chosen = preds[[f'vote_{d}' for d in (classes or DETECTORS)]].to_numpy().argmax(1)
        val_series_acc = float((chosen == split.loc[val_series, f'label_{args.label}_id'].to_numpy()).mean())
        log.append(dict(epoch=epoch, loss=total / n, acc=correct / n, val_loss=val_loss, val_acc=val_acc,
                        val_series_vote_acc=val_series_acc, seconds=time.time() - t0))
        print(f'epoch {epoch:2d}: loss {total / n:.4f} acc {correct / n:.3f} | val loss {val_loss:.4f} '
              f'acc {val_acc:.3f} series(vote) {val_series_acc:.3f} | {time.time() - t0:.0f}s', flush=True)
        if val_acc > best_acc + 1e-3 or best_epoch < 0:
            since_best = 0
        else:
            since_best += 1
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), weights_path)
        if epoch > 3 and since_best >= args.patience:
            break

    model.load_state_dict(torch.load(weights_path, map_location=device))
    t1 = time.time()
    proba = predict_proba(model, X, device)
    inference_seconds = time.time() - t1
    preds = series_predictions(proba, series_index, split, classes)
    for sub in ('training', 'predictions'):
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)
    pd.DataFrame(log).assign(best_epoch=best_epoch).to_csv(
        os.path.join(OUTPUT_DIR, 'training', name + '.csv'), index=False)
    preds.to_csv(os.path.join(OUTPUT_DIR, 'predictions', name + '.csv'), index=False)
    print(f'Best epoch {best_epoch} (val window acc {best_acc:.3f}); inference on all {len(X)} windows '
          f'{inference_seconds:.1f}s; wrote predictions/{name}.csv')


if __name__ == '__main__':
    main()
