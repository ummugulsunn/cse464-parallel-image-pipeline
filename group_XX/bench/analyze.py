"""Usage: python3 analyze.py   (needs matplotlib; run after run_bench.sh)

Turn the benchmark CSVs into summary tables (JSON) and figures for the report.

Each CSV row is one program run; every run already averages 5 timed iterations
after 1 warm-up. For every configuration we take the MEDIAN over the repeated runs
(robust against background noise) and report the min-max spread as well.
"""
import csv, json, statistics as st, sys
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'font.family': ['Helvetica Neue', 'DejaVu Sans'], 'savefig.dpi': 220,
                     'axes.spines.top': False, 'axes.spines.right': False})
COL = {'serial': '#586378', 'omp-static': '#1F6FB2', 'omp-dynamic': '#E2802F', 'mpi': '#13233F'}
LBL = {'omp-static': 'OpenMP static', 'omp-dynamic': 'OpenMP dynamic', 'mpi': 'MPI'}
W = [1, 2, 4, 8]


def load(path):
    g = defaultdict(list)
    for r in csv.DictReader(open(path)):
        key = 'serial' if r['version'] == 'serial' else (
            f"omp-{r['schedule']}" if r['version'] == 'openmp' else 'mpi')
        g[(key, int(r['workers']))].append({k: float(r[k]) for k in
                                            ('pre_ms', 'proc_ms', 'post_ms', 'comm_ms', 'total_ms')})
    out = {}
    for (k, p), runs in g.items():
        d = {f: st.median(x[f] for x in runs) for f in runs[0]}
        d['min'] = min(x['total_ms'] for x in runs)
        d['max'] = max(x['total_ms'] for x in runs)
        d['n'] = len(runs)
        out[(k, p)] = d
    return out


def summarise(tag):
    R = load(f'results_{tag}.csv')
    T1 = R[('serial', 1)]['total_ms']
    rows = []
    for k in ('omp-static', 'omp-dynamic', 'mpi'):
        for p in W:
            d = R[(k, p)]
            S = T1 / d['total_ms']
            rows.append(dict(impl=k, p=p, total=d['total_ms'], min=d['min'], max=d['max'],
                             pre=d['pre_ms'], proc=d['proc_ms'], post=d['post_ms'], comm=d['comm_ms'],
                             speedup=S, eff=S / p, n=d['n']))
    s = R[('serial', 1)]
    return dict(serial=dict(total=T1, pre=s['pre_ms'], proc=s['proc_ms'], post=s['post_ms'],
                            min=s['min'], max=s['max'], n=s['n']), rows=rows)


def get(S, k, p):
    return next(r for r in S['rows'] if r['impl'] == k and r['p'] == p)


def figures(tag, S, title):
    # 1) speedup
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    ax.plot(W, W, '--', color='#999999', lw=1, label='ideal (S = p)')
    for k in ('omp-static', 'omp-dynamic', 'mpi'):
        ax.plot(W, [get(S, k, p)['speedup'] for p in W], 'o-', color=COL[k], label=LBL[k], ms=4)
    ax.axvline(4, color='#cccccc', lw=0.8)
    ax.text(4.15, 1.02, '4 performance\ncores used up', fontsize=7, color='#777777')
    ax.set_xscale('log', base=2); ax.set_yscale('log', base=2)
    ax.set_xticks(W); ax.set_xticklabels(W); ax.set_yticks(W); ax.set_yticklabels(W)
    ax.set_xlabel('threads / processes p'); ax.set_ylabel('speedup  S = T_serial / T_p')
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f'fig_speedup_{tag}.png'); plt.close(fig)

    # 2) efficiency
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = range(len(W)); w = 0.26
    for i, k in enumerate(('omp-static', 'omp-dynamic', 'mpi')):
        ax.bar([j + (i - 1) * w for j in x], [get(S, k, p)['eff'] for p in W], w, color=COL[k], label=LBL[k])
    ax.axhline(1, color='#999999', ls='--', lw=1)
    ax.set_xticks(list(x)); ax.set_xticklabels([f'p = {p}' for p in W])
    ax.set_ylabel('efficiency  E = S / p'); ax.set_ylim(0, 1.15)
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper right')
    fig.tight_layout(); fig.savefig(f'fig_efficiency_{tag}.png'); plt.close(fig)

    # 3) per-stage breakdown (stacked) for serial and every p
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    labels, parts = ['serial'], [[S['serial']['pre'], S['serial']['proc'], S['serial']['post'], 0]]
    for k, short in (('omp-static', 'st'), ('omp-dynamic', 'dyn'), ('mpi', 'mpi')):
        for p in W:
            r = get(S, k, p); labels.append(f'{short}\n{p}'); parts.append([r['pre'], r['proc'], r['post'], r['comm']])
    names = ['1 grayscale + normalise', '2 Sobel', '3 threshold', 'MPI communication']
    cols = ['#A9C9E8', '#1F6FB2', '#F2B27A', '#13233F']
    bottom = [0] * len(labels)
    for i in range(4):
        vals = [q[i] for q in parts]
        ax.bar(range(len(labels)), vals, 0.7, bottom=bottom, color=cols[i], label=names[i])
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('time [ms] (median)')
    ax.legend(fontsize=7, frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(f'fig_stages_{tag}.png'); plt.close(fig)

    # 4) execution time: serial vs OpenMP vs MPI
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    x = range(len(W)); w = 0.26
    for i, k in enumerate(('omp-static', 'omp-dynamic', 'mpi')):
        ax.bar([j + (i - 1) * w for j in x], [get(S, k, p)['total'] for p in W], w, color=COL[k], label=LBL[k])
    ax.axhline(S['serial']['total'], color=COL['serial'], ls='--', lw=1.2, label='Serial')
    ax.set_xticks(list(x)); ax.set_xticklabels([f'p = {p}' for p in W])
    ax.set_ylabel('execution time [ms] (median)')
    ax.set_ylim(0, 1.45 * max([S['serial']['total']] + [r['total'] for r in S['rows']]))
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7, frameon=False, ncol=2, loc='upper right')
    fig.tight_layout(); fig.savefig(f'fig_time_{tag}.png'); plt.close(fig)


if __name__ == '__main__':
    out = {}
    for tag, title in (('4k', '3840 × 2160 (4K UHD, 8.3 MP)'), ('photo24mp', '4284 × 5712 (24.5 MP photo)')):
        S = summarise(tag); out[tag] = S; figures(tag, S, title)
    json.dump(out, open('summary.json', 'w'), indent=1)
    for tag in out:
        print(tag, 'serial', round(out[tag]['serial']['total'], 2), 'ms')
        for r in out[tag]['rows']:
            print(f"  {r['impl']:12s} p={r['p']}  {r['total']:7.2f} ms  S={r['speedup']:.2f}  E={r['eff']:.2f}  comm={r['comm']:.2f}  [{r['min']:.2f}-{r['max']:.2f}]")
