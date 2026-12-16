"""Verify the pinned development inputs and run the preregistered two-second comparison."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from cv_final_project.bottle_stream_labels import build_labels


def check(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Changed input {path}')


def compare(output):
    with np.load(output / 'fit-validation-predictions.npz') as v:
        scenes, ids = np.unique(v['scene'], return_inverse=True)
        draws = np.random.default_rng(2026).integers(len(scenes), size=(2000, len(scenes)))
        scores = {}
        for arm in ['D1', 'D2', 'D4', 'D6', 'D7']:
            cm = np.zeros((len(scenes), 3, 3), dtype=int)
            np.add.at(cm, (ids, v['target'], v[arm + '_prediction']), 1)
            matrices = cm[draws].sum(axis=1)
            denom = matrices.sum(axis=1) + matrices.sum(axis=2)
            scores[arm] = (2 * matrices.diagonal(axis1=1, axis2=2) / np.maximum(1, denom)).mean(axis=1)
        return {arm: np.percentile(scores['D7'] - scores[arm], [2.5, 97.5]).tolist()
                for arm in ['D2', 'D4', 'D6']}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pooled', type=Path)
    cli.add_argument('events', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--fit', action='store_true')
    a = cli.parse_args()
    a.output.mkdir(parents=True)
    config = dict(seed=2026, horizon_frames=40, stride_frames=10, pooling='global',
                  events='b1aa132168bea65c94ff803a619035cf4adb5e6d226eb1454abc28d3ae0ab85b',
                  pooled='7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f',
                  git=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  epochs=20, batch_size=256, lr=0.0003, weight_decay=0.01, dropout=0.1,
                  hidden=128, optimizer='AdamW', activation='GELU', loss='inverse frequency CE',
                  selection='earliest maximum validation macro F1', arms=['D1','D2','D4','D6','D7'],
                  terminal='first unrecovered miss 15cm, tip, placement', device='cpu')
    check(a.events, config['events'])
    check(a.pooled / 'index.json', config['pooled'])
    pooled = json.loads((a.pooled / 'index.json').read_text())
    features = a.pooled / 'global.npy'
    check(features, pooled['representations']['global']['sha256'])
    arrays, summary = build_labels(json.loads(a.events.read_text()), pooled, horizon_frames=40)
    for train, expected, unknown in [(True, [19985, 8766, 4292], 912), (False, [849, 352, 228], 20)]:
        split = arrays['train'] == train
        eligible = split & (arrays['future'] >= 0) & (arrays['target'] >= 0)
        counts = np.bincount(arrays['target'][eligible], minlength=3).tolist()
        if counts != expected or (split & (arrays['target'] < 0)).sum() != unknown:
            raise ValueError(f'Independent membership check failed {train=} {counts=}')
    np.savez(a.output / 'labels.npz', **arrays)
    (a.output / 'coverage.json').write_text(json.dumps(summary, indent=2))
    (a.output / 'config.json').write_text(json.dumps(config, indent=2))
    print('Verified membership', flush=True)
    if not a.fit:
        return
    import wandb
    from cv_final_project.bottle_stream_fit import fit
    name = 'pilot-mlp-bottle-global-h2-seed2026-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    with wandb.init(entity='cv-final-project', project='libero-forecasting', name=name,
                    mode='online', config=config, dir=str(a.output.resolve())) as run:
        print(run.url, flush=True)
        result = fit(np.load(features, mmap_mode='r'), arrays, a.output, run.log)
        (a.output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        bounds = compare(a.output)
        (a.output / 'paired.json').write_text(json.dumps(bounds, indent=2))
        run.summary['selected'] = result['arms']
        run.summary['D7_minus_control'] = bounds
    print('Finished', flush=True)


if __name__ == '__main__':
    main()
