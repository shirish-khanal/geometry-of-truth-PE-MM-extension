"""Experiment 1: is the polarity-sensitive truth direction t_P shared across topics?

For each statement/negation pair and each layer, compute t_G and t_P (see polarity_probe.py) from all
statements, then report:
  * cosine similarity of t_P between pairs (the key precondition for PE-MM: high = shared polarity axis)
  * cosine similarity of t_G between pairs (for comparison)
  * within each pair: |t_P| / |t_G| (how strong the polarity component is) and cos(t_G, t_P)
Writes results/exp1_alignment.json and results/exp1_alignment.png.
"""
import argparse
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'geometry-of-truth')
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import pandas as pd
import torch as t
from utils import collect_acts
from polarity_probe import pair_directions

PAIRS = {
    'cities': ('cities', 'neg_cities'),
    'sp_en_trans': ('sp_en_trans', 'neg_sp_en_trans'),
    'larger_than': ('larger_than', 'smaller_than'),   # comparative reversal rather than literal "not"
}


def load(dataset, model, layer, device):
    acts = collect_acts(dataset, model, layer, center=True, device=device)
    labels = t.tensor(pd.read_csv(os.path.join(REPO, 'datasets', f'{dataset}.csv'))['label'].values,
                      dtype=t.float32, device=device)
    return acts, labels


def cos(a, b):
    return t.nn.functional.cosine_similarity(a, b, dim=0).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='llama-2-13b')
    p.add_argument('--layers', type=int, nargs='+', default=list(range(8, 17)))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', default=os.path.join(HERE, 'results'))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results = {'model': args.model, 'pairs': PAIRS, 'layers': {}}
    for layer in args.layers:
        dirs = {}
        for name, (aff, neg) in PAIRS.items():
            a_acts, a_lab = load(aff, args.model, layer, args.device)
            n_acts, n_lab = load(neg, args.model, layer, args.device)
            dirs[name] = pair_directions(a_acts, a_lab, n_acts, n_lab)
            del a_acts, n_acts
        t.cuda.empty_cache()

        r = {'tP_cos': {}, 'tG_cos': {}, 'within': {}}
        for x, y in itertools.combinations(PAIRS, 2):
            r['tP_cos'][f'{x}|{y}'] = cos(dirs[x][1], dirs[y][1])
            r['tG_cos'][f'{x}|{y}'] = cos(dirs[x][0], dirs[y][0])
        for name, (tG, tP) in dirs.items():
            r['within'][name] = {'tP_over_tG_norm': (tP.norm() / tG.norm()).item(), 'cos_tG_tP': cos(tG, tP)}
        results['layers'][layer] = r
        print(f'layer {layer}: tP cos {r["tP_cos"]}  tG cos {r["tG_cos"]}', flush=True)

    with open(os.path.join(args.out, 'exp1_alignment.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # figure: cosine of t_P (solid) and t_G (dashed) between topic pairs, per layer
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    layers = args.layers
    for key, color in zip(results['layers'][layers[0]]['tP_cos'], ['C0', 'C1', 'C2']):
        axes[0].plot(layers, [results['layers'][l]['tP_cos'][key] for l in layers], '-o', color=color, label=f't_P {key}')
        axes[0].plot(layers, [results['layers'][l]['tG_cos'][key] for l in layers], '--', color=color, label=f't_G {key}')
    axes[0].axhline(0, color='gray', lw=0.5)
    axes[0].set_xlabel('layer'); axes[0].set_ylabel('cosine similarity between topics')
    axes[0].set_title('Are directions shared across topics?'); axes[0].legend(fontsize=7)
    for name, color in zip(PAIRS, ['C0', 'C1', 'C2']):
        axes[1].plot(layers, [results['layers'][l]['within'][name]['tP_over_tG_norm'] for l in layers], '-o', color=color, label=name)
    axes[1].set_xlabel('layer'); axes[1].set_ylabel('|t_P| / |t_G|')
    axes[1].set_title('Strength of polarity component'); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'exp1_alignment.png'), dpi=150)
    print('wrote', os.path.join(args.out, 'exp1_alignment.json'))


if __name__ == '__main__':
    main()
