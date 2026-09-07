import pandas as pd
import numpy as np
import itertools, json
from collections import defaultdict
from scipy.stats import spearmanr

TBL = '/Volumes/Galileo/GitHub/Bnc_julia/Examples/5nodes/NGB2H-main/07_supplementary_files/tables/Table S5 Interaction Scores from all libraries.xlsx'

K_best = np.array([1.179, -1.362, -1.917, -2.382, -1.409,
                   0.83, 0.593, 1.971, 0.675, 1.483, -0.689, -1.89,
                   1.645, -0.832, -0.492])
target = -K_best
PAIR_NAMES = ['AA','AB','AC','AD','AE','BB','BC','BD','BE','CC','CD','CE','DD','DE','EE']
STRONG = ['AD','AC','CE','AE','AB']
MEDIUM = ['DE','CD','EE']
WEAK   = ['BC','BE','BB','AA','CC','DD','BD']
ORTHO  = 'BD'
HOMO_WEAK = ['AA','BB','CC','DD']
HOMO_MED  = 'EE'
labs = ['A','B','C','D','E']
perms = list(itertools.permutations(range(5)))
perm_pair_idx = np.zeros((len(perms), 15, 2), dtype=int)
for pi, perm in enumerate(perms):
    for k, nm in enumerate(PAIR_NAMES):
        a, b = nm[0], nm[1]
        perm_pair_idx[pi, k, 0] = perm[labs.index(a)]
        perm_pair_idx[pi, k, 1] = perm[labs.index(b)]

def eval_all(sub):
    # sub: 5x5 matrix; returns (scores, infos) for all 120 perms
    vals = sub[perm_pair_idx[:, :, 0], perm_pair_idx[:, :, 1]]  # (120, 15)
    ok = ~np.isnan(vals).any(axis=1)
    scores = np.full(len(perms), -1e9)
    infos = [None] * len(perms)
    i_strong = [PAIR_NAMES.index(n) for n in STRONG]
    i_medium = [PAIR_NAMES.index(n) for n in MEDIUM]
    i_weak   = [PAIR_NAMES.index(n) for n in WEAK]
    i_ortho  = PAIR_NAMES.index(ORTHO)
    i_hw     = [PAIR_NAMES.index(n) for n in HOMO_WEAK]
    i_hm     = PAIR_NAMES.index(HOMO_MED)
    if ok.any():
        V = vals[ok]
        # ranks along axis 1 (descending)
        order = np.argsort(np.argsort(-V, axis=1), axis=1)  # rank 0 = largest
        # target ranks (ascending affinity -> use same descending convention)
        t_rank = np.argsort(np.argsort(-target))
        rho = np.array([np.corrcoef(order[i], t_rank)[0,1] for i in range(order.shape[0])])
        s_strong = V[:, i_strong]; s_medium = V[:, i_medium]; s_weak = V[:, i_weak]
        s_ortho = V[:, i_ortho]; s_hw = V[:, i_hw]; s_hm = V[:, i_hm]
        ortho_rank = (V <= s_ortho[:, None]).sum(axis=1)  # >=1 means among weakest (rank 15 = weakest)
        pen = np.zeros(order.shape[0])
        pen += np.where(ortho_rank < 14, 2.0 * (14 - ortho_rank), 0.0)
        gap_sw = s_strong.min(axis=1) - s_weak.max(axis=1)
        pen += np.where(gap_sw <= 0, 1.0 + 5.0 * (-gap_sw), 0.0)
        gap_mw = s_medium.min(axis=1) - s_weak.max(axis=1)
        pen += np.where(gap_mw <= 0, 1.0 + 5.0 * (-gap_mw), 0.0)
        gap_ee = s_hm - s_hw.max(axis=1)
        pen += np.where(gap_ee <= 0, 1.0 + 5.0 * (-gap_ee), 0.0)
        gap_hw = s_strong.min(axis=1) - s_hw.max(axis=1)
        pen += np.where(gap_hw <= 0, 1.0 + 5.0 * (-gap_hw), 0.0)
        pen += np.where(s_ortho > 0.15, 3.0 * (s_ortho / 0.15 - 1.0), 0.0)
        sc = rho - pen
        scores[ok] = sc
        kk = np.where(ok)[0]
        for j, pi in enumerate(kk):
            v = vals[pi]
            infos[pi] = dict(ortho_rank=int(ortho_rank[j]), gap_strong_weak=float(gap_sw[j]),
                             gap_med_weak=float(gap_mw[j]), gap_EE_homos=float(gap_ee[j]),
                             BD_medRD=float(s_ortho[j]))
    return scores, vals, infos

def run_pool(name, peps, M, top_n=25):
    n = len(peps)
    results = []
    cnt = 0
    for combo in itertools.combinations(range(n), 5):
        sub = M[np.ix_(combo, combo)]
        if np.isnan(sub).sum() > 0:
            continue
        cnt += 1
        scores, vals, infos = eval_all(sub)
        best = int(np.argmax(scores))
        if scores[best] > -1e8:
            results.append((scores[best], combo, best, vals[best], infos[best]))
    results.sort(key=lambda x: -x[0])
    print(f'[{name}] complete tuples: {cnt}')
    for sc, combo, perm, vals, info in results[:top_n]:
        names = [peps[i] for i in combo]
        assign = {labs[perms[perm][j]]: names[j] for j in range(5)}
        print(f'  score={sc:.3f} assign={assign}')
        print(f'    medRD={np.round(vals,3)}')
        print(f'    info={info}')
    return [(float(sc), [peps[i] for i in c], int(p), [float(x) for x in v], inf)
            for sc, c, p, v, inf in results[:top_n]]

with open('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/peps.json') as f:
    PJSON = json.load(f)
peps_O = PJSON['O']; peps_P = PJSON['P']; seqs = PJSON['seqs']
M_O = np.load('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/M_O_avg.npy')
M_P = np.load('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/M_P.npy')
M_O_b = np.load('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/M_O_bcipa.npy')

res = {}
res['O_meas'] = run_pool('O_meas', peps_O, M_O)
res['O_bcipa'] = run_pool('O_bcipa', peps_O, M_O_b)
res['P_meas'] = run_pool('P_meas', peps_P, M_P)

# 4H pool: build sparse matrix over top-80 by degree
pairs_all = defaultdict(list)
for sheet in ['CCNG1', 'CCmax']:
    df = pd.read_excel(TBL, sheet_name=sheet)
    for _, r in df.iterrows():
        a, b = str(r['X_peptide']), str(r['Y_peptide'])
        pairs_all[tuple(sorted((a, b)))].append(float(r['med (RNA/DNA)']))
deg = defaultdict(int)
for (a, b) in pairs_all:
    deg[a] += 1; deg[b] += 1
top_peps = sorted(deg, key=lambda p: -deg[p])[:80]
idx4 = {p: i for i, p in enumerate(top_peps)}
M4 = np.full((len(top_peps), len(top_peps)), np.nan)
for (a, b), vs in pairs_all.items():
    if a in idx4 and b in idx4:
        v = float(np.median(vs))
        M4[idx4[a], idx4[b]] = v
        M4[idx4[b], idx4[a]] = v

# clique enumeration with cap
adj = ~np.isnan(M4)
results4 = []
cap = 2_000_000
count = 0
def extend(combo, candidates):
    global count
    if len(combo) == 5:
        count += 1
        if count > cap:
            return False
        sub = M4[np.ix_(combo, combo)]
        scores, vals, infos = eval_all(sub)
        best = int(np.argmax(scores))
        if scores[best] > -1e8:
            results4.append((scores[best], tuple(combo), best, vals[best], infos[best]))
        return True
    for ci, c in enumerate(candidates):
        if len(combo) + (len(candidates) - ci) < 5:
            break
        new_candidates = [d for d in candidates[ci+1:] if adj[c, d]]
        if len(combo) + 1 + len(new_candidates) < 5:
            continue
        ok = extend(combo + [c], new_candidates)
        if not ok:
            return False
    return True

all_nodes = list(range(len(top_peps)))
extend([], all_nodes)
print(f'[4H_meas] complete 5-tuples enumerated: {count}')
results4.sort(key=lambda x: -x[0])
res['4H_meas'] = []
for sc, combo, perm, vals, info in results4[:25]:
    names = [top_peps[i] for i in combo]
    assign = {labs[perms[perm][j]]: names[j] for j in range(5)}
    print(f'  score={sc:.3f} assign={assign}')
    print(f'    medRD={np.round(vals,3)}')
    print(f'    info={info}')
    res['4H_meas'].append((float(sc), names, int(perm), [float(x) for x in vals], info))

with open('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/mining_results.json', 'w') as f:
    json.dump(res, f, indent=1, default=str)
print('saved mining_results.json')
