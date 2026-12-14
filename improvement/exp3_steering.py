"""Experiment 3: do PE-MM directions causally steer the model, on affirmative AND negated statements?

Reuses the repo's intervention setup unchanged (interventions.intervention_experiment / prepare_data):
the direction is added at the end-of-statement and period positions of layers intervene_layer..probe_layer
(8..14 for LLaMA-2-13B), scaled exactly like interventions.py (unit direction times the projection of
mean(true) - mean(false) of the probe's training activations), and the effect is measured as
P(TRUE) - P(FALSE) for the next token after "This statement is:".

Directions (all from layer-14 activations, all probes trained without the evaluation datasets' statements):
  MM(cities)                       repo MMProbe on cities                      (paper method, affirmative only)
  PE-MM(cities | pol larger_than)  PEMMProbe on cities, polarity from larger_than/smaller_than
  PE-MM(cities | pol sp_en_trans)  PEMMProbe on cities, polarity from sp_en_trans/neg_sp_en_trans
                                   NOTE: uses the evaluation topic's labels to estimate the *removed* direction
  PE-MM(cities | pol own)          PEMMProbe on cities, polarity from cities/neg_cities (ablation winner in exp 2;
                                   neg_cities used only to estimate the removed direction, not to fit the probe)
  REF-MM(cities+neg_cities)        repo MMProbe on cities + neg_cities         (paper's recommended direction)
Evaluation: sp_en_trans (the paper's prompt) and neg_sp_en_trans (prompt = negations of the same 4 examples).
Run in venv-nnsight01 (nnsight 0.1 API, like interventions.py), from the repo directory.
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
os.chdir(REPO)  # generate_acts / interventions read config.ini and datasets/ relative to the repo

import pandas as pd
import torch as t
from utils import collect_acts
from probes import MMProbe
from generate_acts import load_model
from interventions import intervention_experiment, prepare_data
from polarity_probe import PEMMProbe, pair_directions

PROMPTS = {
    # identical to interventions.py for llama-2-13b
    'sp_en_trans': """\
The Spanish word 'jirafa' means 'giraffe'. This statement is: TRUE
The Spanish word 'escribir' means 'to write'. This statement is: TRUE
The Spanish word 'gato' means 'cat'. This statement is: TRUE
The Spanish word 'aire' means 'silver'. This statement is: FALSE
""",
    # new: the negations of the same four examples (all four are rows of neg_sp_en_trans.csv)
    'neg_sp_en_trans': """\
The Spanish word 'jirafa' does not mean 'giraffe'. This statement is: FALSE
The Spanish word 'escribir' does not mean 'to write'. This statement is: FALSE
The Spanish word 'gato' does not mean 'cat'. This statement is: FALSE
The Spanish word 'aire' does not mean 'silver'. This statement is: TRUE
""",
}


def load(dataset, model, layer):
    acts = collect_acts(dataset, model, layer, center=True, device='cuda:0')
    labels = t.tensor(pd.read_csv(os.path.join(REPO, 'datasets', f'{dataset}.csv'))['label'].values,
                      dtype=t.float32, device='cuda:0')
    return acts, labels


def scaled(direction, acts, labels):
    """Same scaling as interventions.py."""
    d = direction.to(acts.device)
    d = d / d.norm()
    diff = (acts[labels == 1].mean(0) - acts[labels == 0].mean(0)) @ d
    return (diff * d).cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='llama-2-13b')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--datasets', nargs='+', default=['sp_en_trans', 'neg_sp_en_trans'])
    p.add_argument('--limit', type=int, default=None, help='max statements per subset (smoke test)')
    p.add_argument('--out', default=os.path.join(HERE, 'results'))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    config = configparser.ConfigParser()
    config.read('config.ini')
    start, end = eval(config[args.model]['intervene_layer']), eval(config[args.model]['probe_layer'])
    hidden_states = [(l, o) for l in range(start, end + 1) for o in (-1, 0)]   # noperiod = False

    # directions
    data = {d: load(d, args.model, end) for d in
            ['cities', 'neg_cities', 'sp_en_trans', 'neg_sp_en_trans', 'larger_than', 'smaller_than']}
    tP = {a: pair_directions(*data[a], *data[n])[1] for a, n in
          [('cities', 'neg_cities'), ('sp_en_trans', 'neg_sp_en_trans'), ('larger_than', 'smaller_than')]}
    xc, yc = data['cities']
    xr = t.cat([xc, data['neg_cities'][0]]); yr = t.cat([yc, data['neg_cities'][1]])
    dirs = {
        'MM(cities)': scaled(MMProbe.from_data(xc, yc).direction, xc, yc),
        'PE-MM(cities | pol larger_than)': scaled(PEMMProbe.from_data(xc, yc, [tP['larger_than']]).direction, xc, yc),
        'PE-MM(cities | pol sp_en_trans)': scaled(PEMMProbe.from_data(xc, yc, [tP['sp_en_trans']]).direction, xc, yc),
        'PE-MM(cities | pol own: neg_cities)': scaled(PEMMProbe.from_data(xc, yc, [tP['cities']]).direction, xc, yc),
        'REF-MM(cities+neg_cities)': scaled(MMProbe.from_data(xr, yr).direction, xr, yr),
    }
    names = list(dirs)
    cosines = {f'{a} | {b}': t.nn.functional.cosine_similarity(dirs[a], dirs[b], dim=0).item()
               for i, a in enumerate(names) for b in names[i + 1:]}
    print('direction cosines:', json.dumps(cosines, indent=1), flush=True)
    del data
    t.cuda.empty_cache()

    model = load_model(args.model, 'cuda:0')
    results = []
    for ds in args.datasets:
        for subset in ['true', 'false']:
            queries = prepare_data(PROMPTS[ds], ds, subset=subset)
            if args.limit:
                queries = queries[:args.limit]
            runs = [('none', 'none')] + [(name, 'add' if subset == 'false' else 'subtract') for name in names]
            for name, intervention in runs:
                t0 = time.time()
                direction = dirs[names[0]] if name == 'none' else dirs[name]
                p_diff, tot = intervention_experiment(model, queries, direction, hidden_states,
                                                      intervention=intervention, batch_size=args.batch_size,
                                                      remote=False)
                results.append(dict(dataset=ds, subset=subset, direction=name, intervention=intervention,
                                    n=len(queries), p_diff=p_diff, tot=tot))
                print(f'{ds:16s} {subset:5s} {intervention:8s} {name:34s} p_diff={p_diff:+.3f} tot={tot:.3f} '
                      f'({time.time() - t0:.0f}s, n={len(queries)})', flush=True)

    tag = '_smoke' if args.limit else ''
    with open(os.path.join(args.out, f'exp3_steering{tag}.json'), 'w') as f:
        json.dump({'model': args.model, 'hidden_states': hidden_states, 'prompts': PROMPTS,
                   'direction_cosines': cosines, 'results': results}, f, indent=1)
    summarize(results, names, args.out, tag)


def summarize(results, names, out, tag):
    df = pd.DataFrame(results)
    lines = ['# Experiment 3: causal steering on affirmative and negated statements', '',
             'P(TRUE) - P(FALSE) averaged over statements. "none" = no intervention. Directions are **added** to '
             'false statements (should push towards TRUE, i.e. up) and **subtracted** from true statements (should '
             'push towards FALSE, i.e. down). Effect = change relative to "none".', '']
    rows = []
    for ds in dict.fromkeys(df.dataset):
        lines += [f'## `{ds}`', '', '| direction | false + dir | effect | true − dir | effect | P(T)+P(F) |',
                  '|---|---|---|---|---|---|']
        base = {s: df[(df.dataset == ds) & (df.subset == s) & (df.direction == 'none')].p_diff.item()
                for s in ['true', 'false']}
        lines.append(f'| none | {base["false"]:+.3f} | | {base["true"]:+.3f} | | '
                     f'{df[(df.dataset == ds) & (df.direction == "none")].tot.mean():.2f} |')
        for name in names:
            f_ = df[(df.dataset == ds) & (df.subset == 'false') & (df.direction == name)].p_diff.item()
            t_ = df[(df.dataset == ds) & (df.subset == 'true') & (df.direction == name)].p_diff.item()
            tot = df[(df.dataset == ds) & (df.direction == name)].tot.mean()
            lines.append(f'| {name} | {f_:+.3f} | **{f_ - base["false"]:+.3f}** | {t_:+.3f} | '
                         f'**{t_ - base["true"]:+.3f}** | {tot:.2f} |')
            rows.append(dict(dataset=ds, direction=name, eff_false=f_ - base['false'], eff_true=t_ - base['true']))
        lines.append('')
    md = os.path.join(out, f'exp3_summary{tag}.md')
    with open(md, 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    r = pd.DataFrame(rows)
    dss = list(dict.fromkeys(r.dataset))
    fig, axes = plt.subplots(1, len(dss), figsize=(6.5 * len(dss), 3.8), sharey=True, squeeze=False)
    colors = ['#4c72b0', '#8172b3', '#dd8452', '#c44e52', '#55a868']
    for ax, ds in zip(axes[0], dss):
        b = r[r.dataset == ds]
        xs = np.arange(2); w = 0.8 / len(b)
        for k, (_, row) in enumerate(b.iterrows()):
            vals = [row.eff_false, row.eff_true]
            ax.bar(xs + (k - (len(b) - 1) / 2) * w, vals, w, color=colors[k % 5], label=row.direction)
        ax.axhline(0, color='black', lw=0.6)
        ax.set_xticks(xs); ax.set_xticklabels(['false + direction\n(want > 0)', 'true − direction\n(want < 0)'])
        ax.set_title(ds); ax.set_ylabel('change in P(TRUE) − P(FALSE)')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    png = os.path.join(out, f'exp3{tag}.png')
    fig.savefig(png, dpi=150)
    print('wrote', md, png)


if __name__ == '__main__':
    main()
