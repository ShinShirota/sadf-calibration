"""SADF_stage41: Table (appendix) of Section 6.6 for layouts 2 and 3 -> paper/tab/layouts.tex"""
import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
O = json.load(open(ROOT + 'stage48/layout_numbers.json')); LAB = [('L1', 'G1'), ('L2b', 'G2'), ('L4', 'G3'), ('L5', 'G4'), ('L6', 'G5'), ('L3b', 'G6'), ('H5', r'$\lambda=0.3$'), ('H2', r'$\lambda=0.5$'), ('H3', 'bias SD varies'), ('H4', 'step'), ('H6', 'bumps')]
L = [r'\begin{tabular}{llcccccc}', r'\toprule', r' & & \multicolumn{3}{c}{layout 2} & \multicolumn{3}{c}{layout 3} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}', r'$m$ & Model & F & Fs & C+Fs & F & Fs & C+Fs \\', r'\midrule']
for m in (10, 20, 50):
    first = True
    for k, nm in LAB:
        if f'{k}_m{m}_d2' not in O: continue
        c = []
        for d in (2, 3): o = O[f'{k}_m{m}_d{d}']; c += [f"{o['F']:.2f}", f"{o['Fs']:.2f}", f"{o['C']:.2f} ({o['w']:.2f})"]
        L.append(f"{m if first else ''} & {nm} & " + ' & '.join(c) + r' \\'); first = False
    if m != 50: L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}']; open(ROOT + 'paper/tab/layouts.tex', 'w').write('\n'.join(L) + '\n')
