"""
ROCKET selector (MODEL_SELECTION_PLAN.md, M4): MiniRocket (1,000 kernels by default, multivariate) features of each window and a
linear softmax classifier on them. 3-MSAD used StandardScaler(with_mean=False) + SGDClassifier(log_loss, one-vs-rest,
partial_fit); here that diverged (val accuracy jumping between 0.0001 and 0.46 across passes) and its predict_proba
gave NaN when every one-vs-rest score saturated, so the classifier is a multinomial logistic regression in PyTorch
(full standardisation, Adam, the class weights of train_deep.py, epoch chosen on val window accuracy, fixed seeds).

    python 4_model_selection/train_rocket.py --window-size 32 --label AVUSI-k5-w10-M50-L64 [--class-weights sqrt] [--tag ...]
           [--num-kernels 1000]

The MiniRocket features of all windows are computed once and cached (gitignored, ~11 GB for w = 32 and
10,000 kernels, ~1 GB for 1,000):
    4_model_selection/data/settings_six/rocket_w<w>[_k<num_kernels>]_features.npy   (N, F) float32, window order of
    windows_w<w>.npz
Outputs: as train_deep.py — training/rocket_w<w>[_<tag>]_<label>.csv, predictions/rocket_w<w>[_<tag>]_<label>.csv,
weights/rocket_w<w>[_<tag>]_<label>.pt (gitignored).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DETECTORS, OUTPUT_DIR, SELECTOR_LABELS, WINDOWS_DIR  # noqa: E402
from train_deep import class_weights, load_data, series_predictions  # noqa: E402

CHUNK = 20000


def features_path(window_size, num_kernels=10000):
    suffix = '' if num_kernels == 10000 else f'_k{num_kernels}'  # 10,000: the original cache name
    return os.path.join(WINDOWS_DIR, f'rocket_w{window_size}{suffix}_features.npy')


def rocket_features(X, window_size, seed, n_jobs, num_kernels=1000, fit_size=10000):
    """MiniRocket features of every window, cached on disk; the kernels are fitted on a random subset."""
    path = features_path(window_size, num_kernels)
    if os.path.exists(path):
        F = np.load(path, mmap_mode='r')
        if F.shape[0] == len(X):
            return F
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rocket = MiniRocketMultivariate(num_kernels=num_kernels, random_state=seed, n_jobs=n_jobs)
    rocket.fit(X[rng.choice(len(X), min(fit_size, len(X)), replace=False)])
    first = np.asarray(rocket.transform(X[:2]), dtype=np.float32)
    tmp = path[:-len('.npy')] + '.tmp.npy'
    F = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(len(X), first.shape[1]))
    for i in range(0, len(X), CHUNK):
        F[i:i + CHUNK] = np.asarray(rocket.transform(X[i:i + CHUNK]), dtype=np.float32)
    F.flush()
    del F
    os.replace(tmp, path)
    print(f'MiniRocket features {len(X)} x {first.shape[1]} in {time.time() - t0:.0f}s -> {os.path.relpath(path)}')
    return np.load(path, mmap_mode='r')


def chunks(index, size=CHUNK):
    return [index[i:i + size] for i in range(0, len(index), size)]


def standardiser(F, index):
    """Mean and std of the train features (two chunked passes, float64 accumulation)."""
    total, sq, n = 0.0, 0.0, 0
    for idx in chunks(index):
        x = np.asarray(F[idx], dtype=np.float64)
        total, sq, n = total + x.sum(0), sq + (x ** 2).sum(0), n + len(x)
    mean = total / n
    std = np.sqrt(np.maximum(sq / n - mean ** 2, 0))
    return mean.astype(np.float32), np.where(std > 1e-8, std, 1.0).astype(np.float32)


def predict_proba(model, F, index, mean, std, device):
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for idx in chunks(index):
            x = torch.from_numpy((np.asarray(F[idx]) - mean) / std).to(device)
            out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--window-size', type=int, required=True)
    p.add_argument('--label', choices=SELECTOR_LABELS, required=True)
    p.add_argument('--class-weights', choices=['balanced', 'sqrt', 'none'], default='sqrt')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--tag', default='')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-jobs', type=int, default=12)
    p.add_argument('--num-kernels', type=int, default=1000,
                   help='MiniRocket features (rounded down to a multiple of 84). 1,000 matched 10,000 on val within '
                        '0.005 for every label at a tenth of the cache size')
    args = p.parse_args(argv)
    name = f'rocket_w{args.window_size}{"_" + args.tag if args.tag else ""}_{args.label}'

    split, X, y, window_set, series_index = load_data(args.window_size, args.label)
    F = rocket_features(X, args.window_size, args.seed, args.n_jobs, args.num_kernels)
    rng = np.random.default_rng(args.seed)
    train_idx = np.flatnonzero(window_set == 'train')
    val_idx = np.flatnonzero(window_set == 'val')

    import torch
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mean, std = standardiser(F, train_idx)
    n_classes = len(DETECTORS)
    model = torch.nn.Linear(F.shape[1], n_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(y[train_idx], n_classes, args.class_weights).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f'{name}: class weights {args.class_weights}, lr {args.lr}, weight decay {args.weight_decay}; '
          f'{len(train_idx)} train / {len(val_idx)} val windows, {F.shape[1]} features, device {device}')

    val_series = split.set.to_numpy() == 'val'
    weights_dir = os.path.join(WINDOWS_DIR, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    weights_path = os.path.join(weights_dir, name + '.pt')
    log, best_acc, best_epoch = [], -1.0, -1
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        total, n = 0.0, 0
        for idx in chunks(rng.permutation(train_idx)):
            idx = np.sort(idx)  # sorted reads from the memmap are much faster
            x = torch.from_numpy((np.asarray(F[idx]) - mean) / std).to(device)
            t = torch.from_numpy(y[idx]).long().to(device)
            for b in torch.randperm(len(idx), device=device).split(args.batch_size):
                optimizer.zero_grad()
                loss = criterion(model(x[b]), t[b])
                loss.backward()
                optimizer.step()
                total, n = total + loss.item() * len(b), n + len(b)
        proba = predict_proba(model, F, val_idx, mean, std, device)
        val_acc = float((proba.argmax(1) == y[val_idx]).mean())
        preds = series_predictions(proba, series_index[val_idx], split)[val_series]
        chosen = preds[[f'vote_{d}' for d in DETECTORS]].to_numpy().argmax(1)
        series_acc = float((chosen == split.loc[val_series, f'label_{args.label}_id'].to_numpy()).mean())
        log.append(dict(epoch=epoch, loss=total / n, val_acc=val_acc, val_series_vote_acc=series_acc,
                        seconds=time.time() - t0))
        print(f'epoch {epoch}: loss {total / n:.4f} | val acc {val_acc:.3f} series(vote) {series_acc:.3f} | '
              f'{time.time() - t0:.0f}s', flush=True)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save({'state_dict': model.state_dict(), 'mean': mean, 'std': std}, weights_path)

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=False)['state_dict'])
    proba = predict_proba(model, F, np.arange(len(F)), mean, std, device)
    preds = series_predictions(proba, series_index, split)
    for sub in ('training', 'predictions'):
        os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)
    pd.DataFrame(log).assign(best_epoch=best_epoch).to_csv(os.path.join(OUTPUT_DIR, 'training', name + '.csv'),
                                                           index=False)
    preds.to_csv(os.path.join(OUTPUT_DIR, 'predictions', name + '.csv'), index=False)
    print(f'Best epoch {best_epoch} (val window acc {best_acc:.3f}); wrote predictions/{name}.csv')


if __name__ == '__main__':
    main()
