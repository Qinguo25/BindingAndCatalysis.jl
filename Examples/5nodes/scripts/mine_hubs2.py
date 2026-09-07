import pandas as pd
import numpy as np
import itertools, json
from collections import defaultdict

TBL = '/Volumes/Galileo/GitHub/Bnc_julia/Examples/5nodes/NGB2H-main/07_supplementary_files/tables/Table S5 Interaction Scores from all libraries.xlsx'

# all 8 confirmed expressive profiles (log10 K), order: AA AB AC AD AE BB BC BD BE CC CD CE DD DE EE
PROFILES = [
    np.array([-0.086, 1.169, 1.807, -0.414, 1.82, -0.165, 2.0, 0.06, -2.469, 1.876, -1.083, -2.848, 0.831, -2.663, 1.118]),
    np.array([0.058, 0.954, 0.34, -0.586, 0.861, 0.653, -0.652, -0.056, -2.027, -1.478, -1.72, -2.74, 0.041, -2.603, 1.391]),
    np.array([1.397, 0.608, 0.323, -0.26, 1.161, 1.933, -2.147, 1.926, -1.375, 0.906, -1.555, -1.812, 1.265, -1.3, -0.078]),
    np.array([-0.192, 0.303, -0.438, -0.752, -0.116, -0.419, -0.911, 2.0, -2.086, -0.352, -1.627, -3.0, 2.0, -2.956, -0.687]),
    np.array([0.709, 0.678, 1.197, -0.302, 1.603, -0.927, 0.306, 1.207, -2.646, -0.07, -1.06, -2.848, 1.558, -2.892, -0.256]),
    np.array([0.177, 0.426, 1.217, -0.354, 0.721, -0.637, -0.613, 1.276, -2.565, -0.665, -0.897, -2.624, 0.979, -2.673, -1.194]),
    np.array([1.128, 1.423, 2.0, -0.411, 2.0, -0.177, 0.216, -0.453, -1.99, -0.517, -1.341, -2.423, 1.23, -2.484, -0.085]),
    np.array([0.059, 1.633, -0.587, -1.094, -0.229, -0.444, 1.744, 1.66, 0.149, 1.299, -1.241, -2.268, 1.136, -2.125, 1.073]),
]
targets = [-p for p in PROFILES]  # higher = stronger

PAIR_NAMES = ['AA','AB','AC','AD','AE','BB','BC','BD','BE','CC','CD','CE','DD','DE','EE']
labs = ['A','B','C','D','E']
perms = list(itertools.permutations(range(5)))
perm_pair_idx = np.zeros((len(perms), 15, 2), dtype=int)
for pi, perm in enumerate(perms):
    for k, nm in enumerate(PAIR_NAMES):
        a, b = nm[0], nm[1]
        perm_pair_idx[pi, k, 0] = perm[labs.index(a)]
        perm_pair_idx[pi, k, 1] = perm[labs.index(b)]

i_BD = PAIR_NAMES.index('BD')
i_hw = [PAIR_NAMES.index(n) for n in ['AA','BB','CC','DD']]
i_EE = PAIR_NAMES.index('EE')
i_strong_tri = [PAIR_NAMES.index(n) for n in ['CE','DE','CD']]   # always strong
i_A_weak = [PAIR_NAMES.index(n) for n in ['AB','AC','AE']]       # A binds weakly
i_AD = PAIR_NAMES.index('AD')
i_BE = PAIR_NAMES.index('BE')

def eval_all(sub):
    vals = sub[perm_pair_idx[:, :, 0], perm_pair_idx[:, :, 1]]
    ok = ~np.isnan(vals).any(axis=1)
    scores = np.full(len(perms), -1e9)
    if not ok.any():
        return scores, vals
    V = vals[ok]
    order = np.argsort(np.argsort(-V, axis=1), axis=1)
    best_rho = np.zeros(V.shape[0])
    for t in targets:
        t_rank = np.argsort(np.argsort(-t))
        rho = np.array([np.corrcoef(order[i], t_rank)[0, 1] for i in range(order.shape[0])])
        best_rho = np.maximum(best_rho, rho)
    # consensus constraints
    s_BD = V[:, i_BD]
    s_hw = V[:, i_hw]
    s_EE = V[:, i_EE]
    s_tri = V[:, i_strong_tri]
    s_Aw = V[:, i_A_weak]
    s_AD = V[:, i_AD]
    pen = np.zeros(V.shape[0])
    # BD must be among the 3 weakest of the 15
    bd_rank = (V <= s_BD[:, None]).sum(axis=1)
    pen += np.where(bd_rank < 13, 1.5 * (13 - bd_rank), 0.0)
    # BD absolutely weak
    pen += np.where(s_BD > 0.3, 4.0 * (s_BD / 0.3 - 1.0), 0.0)
    # strong triangle (CE,DE,CD) must dominate A-weak edges and homodimers
    gap_tri_A = s_tri.min(axis=1) - np.maximum(s_Aw.max(axis=1), s_hw.max(axis=1))
    pen += np.where(gap_tri_A <= 0, 1.0 + 4.0 * (-gap_tri_A), 0.0)
    # AD above A's other edges
    gap_AD = s_AD - s_Aw.max(axis=1)
    pen += np.where(gap_AD <= 0, 1.0 + 4.0 * (-gap_AD), 0.0)
    # homodimers weak (except EE)
    gap_EE = s_EE - s_hw.max(axis=1)
    pen += np.where(gap_EE <= 0, 0.5 + 2.0 * (-gap_EE), 0.0)
    # homodimers absolutely not strong
    pen += np.where(s_hw.max(axis=1) > 0.5, 2.0 * (s_hw.max(axis=1) / 0.5 - 1.0), 0.0)
    sc = best_rho - pen
    scores[ok] = sc
    return scores, vals

# load measured pairs
pairs = defaultdict(list)
for sheet in ['CCNG1', 'CCmax']:
    df = pd.read_excel(TBL, sheet_name=sheet)
    for _, r in df.iterrows():
        a, b = str(r['X_peptide']), str(r['Y_peptide'])
        pairs[tuple(sorted((a, b)))].append(float(r['med (RNA/DNA)']))
med = {k: float(np.median(v)) for k, v in pairs.items()}
BG = 0.07
nb = defaultdict(dict)
for (a, b), v in med.items():
    nb[a][b] = v
    nb[b][a] = v

strong_nb = {a: [b for b, v in nb[a].items() if v > 0.5] for a in nb}
hubs = sorted(strong_nb, key=lambda a: -len(strong_nb[a]))[:300]
print('hubs considered:', len(hubs))

results = []
N = 0
for A in hubs:
    partners = sorted(strong_nb[A], key=lambda b: -nb[A][b])[:18]
    for combo in itertools.combinations(partners, 4):
        pep5 = [A] + list(combo)
        M5 = np.full((5, 5), BG)
        for i in range(5):
            for j in range(i + 1, 5):
                v = nb[pep5[i]].get(pep5[j], BG)
                M5[i, j] = v
                M5[j, i] = v
        scores, vals = eval_all(M5)
        best = int(np.argmax(scores))
        if scores[best] > 0.0:
            results.append((scores[best], tuple(pep5), best, vals[best]))
        N += 1
print('tuples evaluated:', N)
results.sort(key=lambda x: -x[0])
print('candidates kept:', len(results))
out = []
for sc, pep5, perm, vals in results[:3000]:
    names = list(pep5)
    assign = {labs[perms[perm][j]]: names[j] for j in range(5)}
    out.append(dict(score=float(sc), assign=assign, medRD=[float(x) for x in vals]))
    if len(out) <= 30:
        print(f'score={sc:.3f} {assign}')
        print(f'  medRD={np.round(vals,3)}')
with open('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/hub_candidates2.json', 'w') as f:
    json.dump(out, f, indent=1)
print('saved hub_candidates2.json with', len(out), 'candidates')
