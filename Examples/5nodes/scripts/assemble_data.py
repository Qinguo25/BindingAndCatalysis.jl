import pandas as pd
import numpy as np
import itertools, json, math
from collections import defaultdict

TBL = '/Volumes/Galileo/GitHub/Bnc_julia/Examples/5nodes/NGB2H-main/07_supplementary_files/tables/Table S5 Interaction Scores from all libraries.xlsx'
SRC = '/Volumes/Galileo/GitHub/Bnc_julia/Examples/5nodes/41467_2023_38697_MOESM14_ESM/Source_data.xlsx'

def build_matrix_from_sheet(sheet, valcol='med (RNA/DNA)'):
    df = pd.read_excel(TBL, sheet_name=sheet)
    # average over both orientations
    pairs = defaultdict(list)
    for _, r in df.iterrows():
        a, b = r['X_peptide'], r['Y_peptide']
        key = tuple(sorted((a, b)))
        pairs[key].append(r[valcol])
    peps = sorted(set(df.X_peptide.unique()) | set(df.Y_peptide.unique()))
    idx = {p: i for i, p in enumerate(peps)}
    M = np.full((len(peps), len(peps)), np.nan)
    for (a, b), vs in pairs.items():
        v = float(np.median(vs))
        M[idx[a], idx[b]] = v
        M[idx[b], idx[a]] = v
    return peps, M

peps_O, M_O = build_matrix_from_sheet('CC0_1')
peps_P, M_P = build_matrix_from_sheet('CC1')
peps_O2, M_O2 = build_matrix_from_sheet('CC0_2')

# O-series: average the two replicates (CC0_1, CC0_2)
M_O_avg = np.nanmean([M_O, M_O2], axis=0)

# bcipa predicted scores for O-series (higher = stronger)
bc = pd.read_csv('/Volumes/Galileo/GitHub/Bnc_julia/Examples/5nodes/NGB2H-main/03_iCipa/data/mason.bcipa.score',
                 header=None, names=['x', 'y', 's'])
Mb = np.full((16, 16), np.nan)
idxO = {p: i for i, p in enumerate(peps_O)}
for _, r in bc.iterrows():
    if r.x in idxO and r.y in idxO:
        Mb[idxO[r.x], idxO[r.y]] = r.s
        Mb[idxO[r.y], idxO[r.x]] = r.s

# sequences
seq_df = pd.read_excel('/Volumes/Galileo/GitHub/Bnc_julia/Examples/5nodes/NGB2H-main/07_supplementary_files/tables/Table S2 Sequences of proteins used in libraries.xlsx', sheet_name='Sequences')
seqs = {}
for _, r in seq_df.iterrows():
    name = str(r.iloc[0]).lstrip('>').strip()
    seqs[name] = str(r.iloc[1]).strip()
print('sequences:', len(seqs))
print('O pep seq sample:', {p: seqs.get(p, '?') for p in peps_O[:5]})
print('P pep seq sample:', {p: seqs.get(p, '?') for p in peps_P[:5]})

# coverage of the 4H sparse data (CCNG1 + CCmax), medRD-based
def sparse_matrix(sheet):
    df = pd.read_excel(TBL, sheet_name=sheet)
    pairs = defaultdict(list)
    for _, r in df.iterrows():
        key = tuple(sorted((str(r['X_peptide']), str(r['Y_peptide']))))
        pairs[key].append(r['med (RNA/DNA)'])
    return pairs

pairs_ng = sparse_matrix('CCNG1')
pairs_cm = sparse_matrix('CCmax')
allp = defaultdict(list)
for d in (pairs_ng, pairs_cm):
    for k, v in d.items():
        allp[k].extend(v)
print('CCNG1 pairs:', len(pairs_ng), ' CCmax pairs:', len(pairs_cm), ' union:', len(allp))
deg = defaultdict(set)
for (a, b) in allp:
    deg[a].add(b); deg[b].add(a)
n_pep = len(deg)
print('4H peptides in measured data:', n_pep)
degdist = sorted((len(v) for v in deg.values()), reverse=True)
print('top degrees:', degdist[:20])

# find complete 5-cliques in measured data
high_cov = [p for p in deg if len(deg[p]) >= 20]
print('peptides with >=20 measured partners:', len(high_cov))
def complete5(peps):
    found = 0
    best = []
    peps = sorted(peps)
    for combo in itertools.combinations(peps, 5):
        ok = True
        for a, b in itertools.combinations(combo, 2):
            if (a, b) not in allp:
                ok = False
                break
        if ok:
            found += 1
            best.append(combo)
            if found >= 100:
                break
    return found, best
for thresh in (60, 50, 40, 30, 20):
    cand = [p for p in deg if len(deg[p]) >= thresh]
    if len(cand) > 80:
        cand = cand[:80]
    n5, _ = complete5(cand)
    print(f'threshold {thresh}: {len(cand)} candidates -> complete 5-tuples (first 100): {n5}')

np.save('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/M_O_avg.npy', M_O_avg)
np.save('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/M_P.npy', M_P)
np.save('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/M_O_bcipa.npy', Mb)
with open('/var/folders/h4/3qz3f_xd1sl4fy4890w3cpy80000gn/T/opencode/peps.json', 'w') as f:
    json.dump({'O': peps_O, 'P': peps_P, 'seqs': seqs}, f)
print('saved matrices')
