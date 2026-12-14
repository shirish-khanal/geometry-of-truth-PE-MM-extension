"""Experiment 2: does PE-MM, trained on affirmative statements only, generalize better than the paper's probes?

Protocol follows the repo's generalization.ipynb (layer from config.ini, every dataset centered separately,
80/20 split of the training dataset with a seeded torch.randperm, out-of-distribution datasets scored with
probe.pred(acts, iid=False), the held-out 20% of the training dataset with iid=True).

Train sets (affirmative only): cities, sp_en_trans, larger_than.
Methods:
  LR      repo LRProbe on the train set                       (paper baseline)
  MM      repo MMProbe on the train set                       (paper baseline)
  PE-MM   PEMMProbe on the train set, polarity direction(s) estimated from an auxiliary pair of a
          *different* topic; variants: each other pair alone, and both other pairs together
  REF-MM  repo MMProbe on train set + its own negation        (paper's recommended setup; uses negated
          training data of the same topic, so it is a reference, not a competitor)
Datasets used to estimate polarity are excluded from scoring for every method in that comparison
(see summarize()). Results: results/exp2_generalization.json (raw), results/exp2_summary.md, results/exp2.png
"""
import argparse
import configparser
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'geometry-of-truth')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import torch as t
from utils import collect_acts
from probes import LRProbe, MMProbe
from polarity_probe import PEMMProbe, pair_directions

VAL_DATASETS = [  # same list as generalization.ipynb
    'cities', 'neg_cities', 'larger_than', 'smaller_than', 'sp_en_trans', 'neg_sp_en_trans',
    'cities_cities_conj', 'cities_cities_disj', 'companies_true_false', 'common_claim_true_false',
    'counterfact_true_false',
]
PAIRS = {'cities': 'neg_cities', 'sp_en_trans': 'neg_sp_en_trans', 'larger_than': 'smaller_than'}
NEGATED = ['neg_cities', 'neg_sp_en_trans', 'smaller_than']


def split_mask(n, seed, split):
    """Identical to utils.DataManager.add_dataset's split."""
    t.manual_seed(seed)
    return t.randperm(n) < int(split * n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='llama-2-13b')
    p.add_argument('--layer', type=int, default=None, help='default: probe_layer from config.ini')
    p.add_argument('--train_sets', nargs='+', default=list(PAIRS))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--split', type=float, default=0.8)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', default=os.path.join(HERE, 'results'))
    p.add_argument('--tag', default='')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    config = configparser.ConfigParser()
    config.read(os.path.join(REPO, 'config.ini'))
    layer = args.layer if args.layer is not None else eval(config[args.model]['probe_layer'])
    print(f'model={args.model} layer={layer} seeds={args.seeds} train_sets={args.train_sets}', flush=True)

    # load every dataset once (centered per dataset, as DataManager does)
    data = {}
    for d in VAL_DATASETS:
        t0 = time.time()
        acts = collect_acts(d, args.model, layer, center=True, device=args.device)
        labels = t.tensor(pd.read_csv(os.path.join(REPO, 'datasets', f'{d}.csv'))['label'].values,
                          dtype=t.float32, device=args.device)
        data[d] = (acts, labels)
        t.cuda.empty_cache()
        print(f'  loaded {d}: {tuple(acts.shape)} in {time.time() - t0:.1f}s', flush=True)

    # polarity directions per auxiliary pair, from all of that pair's statements
    t_P = {aff: pair_directions(*data[aff], *data[neg])[1] for aff, neg in PAIRS.items()}

    records = []

    def evaluate(probe, method, train, source, seed, train_parts, neg_val=None, neg_val_in_dist=False):
        """Score probe on every dataset; datasets in train_parts are scored on their held-out split.
        neg_val: (name, acts, labels) of the negated dataset's held-out 20%, recorded as '<name>@val' so that
        all methods can be compared on exactly the same statements (used by the own-polarity ablation)."""
        if neg_val is not None:
            name, acts, labels = neg_val
            acc = (probe.pred(acts, iid=neg_val_in_dist) == labels).float().mean().item()
            records.append(dict(seed=seed, train=train, method=method, source=source, dataset=f'{name}@val',
                                acc=acc, in_dist=neg_val_in_dist))
        for d in VAL_DATASETS:
            if d in train_parts:
                acts, labels = train_parts[d]['val']
                acc = (probe.pred(acts, iid=True) == labels).float().mean().item()
                in_dist = True
            else:
                acts, labels = data[d]
                acc = (probe.pred(acts, iid=False) == labels).float().mean().item()
                in_dist = False
            records.append(dict(seed=seed, train=train, method=method, source=source, dataset=d,
                                acc=acc, in_dist=in_dist))

    for seed in args.seeds:
        for train in args.train_sets:
            neg = PAIRS[train]
            parts = {}
            for d in (train, neg):
                acts, labels = data[d]
                m = split_mask(len(labels), seed, args.split)
                parts[d] = {'train': (acts[m], labels[m]), 'val': (acts[~m], labels[~m])}
            x, y = parts[train]['train']
            only_train = {train: parts[train]}
            nv = (neg, *parts[neg]['val'])

            t.manual_seed(seed)
            evaluate(LRProbe.from_data(x, y, device=args.device), 'LR', train, None, seed, only_train, nv)
            evaluate(MMProbe.from_data(x, y, device=args.device), 'MM', train, None, seed, only_train, nv)

            others = [a for a in PAIRS if a != train]
            sources = [[a] for a in others] + [others]
            for src in sources:
                probe = PEMMProbe.from_data(x, y, [t_P[a] for a in src], device=args.device)
                evaluate(probe, 'PE-MM', train, '+'.join(src), seed, only_train, nv)

            # ablation: polarity direction from the training topic's OWN negation, estimated on the train splits
            # only; the probe itself is still fitted on affirmative statements only. Scored on neg's held-out 20%.
            own_tP = pair_directions(*parts[train]['train'], *parts[neg]['train'])[1]
            probe = PEMMProbe.from_data(x, y, [own_tP], device=args.device)
            evaluate(probe, 'PE-MM-own', train, 'own', seed, only_train, nv)

            xr = t.cat([x, parts[neg]['train'][0]]); yr = t.cat([y, parts[neg]['train'][1]])
            evaluate(MMProbe.from_data(xr, yr, device=args.device), 'REF-MM', train, None, seed, parts, nv,
                     neg_val_in_dist=True)
            print(f'seed {seed} train {train}: done', flush=True)

    raw_path = os.path.join(args.out, f'exp2_generalization{args.tag}.json')
    with open(raw_path, 'w') as f:
        json.dump({'model': args.model, 'layer': layer, 'seeds': args.seeds, 'split': args.split,
                   'records': records}, f, indent=1)
    print('wrote', raw_path)
    summarize(records, args, layer)


def summarize(records, args, layer):
    df = pd.DataFrame(records)
    lines = [f'# Experiment 2: generalization of probes trained on affirmative statements only',
             f'', f'Model {args.model}, layer {layer}, seeds {args.seeds}. Accuracy in %, mean ± std over seeds.',
             f'Scored datasets exclude the training set and every dataset used to estimate polarity in that row\'s '
             f'comparison block. REF-MM is trained on the training set **plus its own negation**, so its entry for '
             f'that negation (marked *) is in-distribution.', '']
    plot_rows = []
    for train in args.train_sets:
        neg = PAIRS[train]
        others = [a for a in PAIRS if a != train]
        for src in [[a] for a in others] + [others]:
            aux = set(sum(([a, PAIRS[a]] for a in src), []))
            scored = [d for d in VAL_DATASETS if d != train and d not in aux]
            negs = [d for d in NEGATED if d in scored]
            src_name = '+'.join(src)
            lines += [f'## Train: `{train}` | polarity from: `{src_name}` pair(s)', '',
                      '| method | ' + ' | '.join(scored) + ' | **avg negated** | **avg all** |',
                      '|' + '---|' * (len(scored) + 3)]
            for method in ['LR', 'MM', 'PE-MM', 'REF-MM']:
                sub = df[(df.train == train) & (df.method == method)]
                if method == 'PE-MM':
                    sub = sub[sub.source == src_name]
                per_seed = sub.pivot_table(index='seed', columns='dataset', values='acc')[scored] * 100
                cells = []
                for d in scored:
                    mark = '*' if method == 'REF-MM' and d == neg else ''
                    cells.append(f'{per_seed[d].mean():.1f}±{per_seed[d].std(ddof=0):.1f}{mark}')
                avg_neg = per_seed[negs].mean(axis=1)
                avg_all = per_seed.mean(axis=1)
                cells += [f'**{avg_neg.mean():.1f}±{avg_neg.std(ddof=0):.1f}**',
                          f'**{avg_all.mean():.1f}±{avg_all.std(ddof=0):.1f}**']
                lines.append(f'| {method} | ' + ' | '.join(cells) + ' |')
                plot_rows.append(dict(train=train, source=src_name, method=method,
                                      neg_mean=avg_neg.mean(), neg_std=avg_neg.std(ddof=0),
                                      all_mean=avg_all.mean(), all_std=avg_all.std(ddof=0)))
            lines.append('')

    # ablation: everything scored on the SAME held-out 20% of the training topic's own negation
    lines += ['## Ablation: cross-topic vs own-topic polarity direction',
              '',
              'Accuracy on the held-out 20% of the training topic\'s negated dataset (identical statements for every '
              'method). PE-MM-own estimates the polarity direction from the *training splits* of the topic and its '
              'negation; its probe is still fitted on affirmative statements only. REF-MM trains on the negation, '
              'so it is in-distribution here (upper reference).', '',
              '| train | tested on | LR | MM | ' + ' | '.join(f'PE-MM ({s})' for s in ['other 1', 'other 2', 'both others'])
              + ' | **PE-MM-own** | REF-MM |', '|' + '---|' * 9]
    abl_rows = []
    for train in args.train_sets:
        neg = PAIRS[train]
        sub = df[(df.train == train) & (df.dataset == f'{neg}@val')]
        def stat(s):
            v = s.groupby('seed').acc.mean() * 100
            return v.mean(), v.std(ddof=0)
        others = [a for a in PAIRS if a != train]
        cols = [('LR', None), ('MM', None)] + [('PE-MM', s) for s in [others[0], others[1], '+'.join(others)]] \
            + [('PE-MM-own', 'own'), ('REF-MM', None)]
        cells = []
        for m, s in cols:
            q = sub[sub.method == m] if s is None else sub[(sub.method == m) & (sub.source == s)]
            mu, sd = stat(q)
            cells.append(f'{mu:.1f}±{sd:.1f}')
            abl_rows.append(dict(train=train, label=m if s is None else (m if m == 'PE-MM-own' else f'PE-MM\n({s})'),
                                 method=m, mean=mu, std=sd))
        lines.append(f'| `{train}` | `{neg}` (held-out) | ' + ' | '.join(cells) + ' |')
    lines.append('')
    md_path = os.path.join(args.out, f'exp2_summary{args.tag}.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    print('wrote', md_path)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'LR': '#8c8c8c', 'MM': '#4c72b0', 'PE-MM': '#dd8452', 'PE-MM-own': '#c44e52', 'REF-MM': '#55a868'}
    pr = pd.DataFrame(plot_rows)
    trains = list(dict.fromkeys(pr.train))
    n_src = pr.groupby('train').source.nunique().max()
    fig, axes = plt.subplots(len(trains), n_src, figsize=(3.4 * n_src, 2.9 * len(trains)), sharey=True,
                             squeeze=False)
    for i, train in enumerate(trains):
        srcs = list(dict.fromkeys(pr[pr.train == train].source))
        for j, src in enumerate(srcs):
            ax = axes[i][j]
            b = pr[(pr.train == train) & (pr.source == src)]
            xs = np.arange(len(b))
            ax.bar(xs, b.neg_mean, yerr=b.neg_std, color=[colors[m] for m in b.method], capsize=3)
            for x_, v in zip(xs, b.neg_mean):
                ax.text(x_, v + 2, f'{v:.0f}', ha='center', fontsize=7)
            ax.set_xticks(xs); ax.set_xticklabels(b.method, fontsize=8)
            ax.set_title(f'train: {train}  |  polarity from: {src}', fontsize=8)
            ax.axhline(50, color='gray', lw=0.6, ls='--'); ax.set_ylim(0, 110)
        axes[i][0].set_ylabel('acc. on negated\ndatasets (%)', fontsize=8)
    fig.suptitle('Probes trained on affirmative statements only: accuracy on negated/reversed datasets '
                 '(not used for polarity); dashed = chance', fontsize=9)
    fig.tight_layout()
    png = os.path.join(args.out, f'exp2{args.tag}.png')
    fig.savefig(png, dpi=150)
    print('wrote', png)

    ab = pd.DataFrame(abl_rows)
    fig, axes = plt.subplots(1, len(trains), figsize=(4.6 * len(trains), 4.2), sharey=True, squeeze=False)
    for ax, train in zip(axes[0], trains):
        b = ab[ab.train == train]
        xs = np.arange(len(b))
        ax.bar(xs, b['mean'], yerr=b['std'], color=[colors[m] for m in b.method], capsize=3)
        for x_, v in zip(xs, b['mean']):
            ax.text(x_, v + 2, f'{v:.0f}', ha='center', fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels([l.replace('\n', ' ') for l in b.label], fontsize=7, rotation=35, ha='right')
        ax.set_title(f'train: {train}  →  test: {PAIRS[train]} (held-out)', fontsize=8)
        ax.axhline(50, color='gray', lw=0.6, ls='--'); ax.set_ylim(0, 110)
    axes[0][0].set_ylabel('accuracy (%)')
    fig.suptitle('Ablation: polarity direction from other topics vs from the same topic', fontsize=9)
    fig.tight_layout()
    png = os.path.join(args.out, f'exp2_ablation{args.tag}.png')
    fig.savefig(png, dpi=150)
    print('wrote', png)


if __name__ == '__main__':
    main()
