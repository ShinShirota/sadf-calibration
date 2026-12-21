import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'
import json
t3 = json.load(open(ROOT + 'paper/numbers.json'))['t3']; c = json.load(open(ROOT + 'audit/common_numbers.json')); LAB = {'L1': 'G1', 'L2b': 'G2', 'L4': 'G3', 'L5': 'G4', 'L6': 'G5', 'L3b': 'G6'}; L = []
for k, g in LAB.items():
    com = [c[f'{k}_m{m}']['M2'] / c[f'{k}_m{m}']['oracle'] for m in (10, 20, 50)]; cf = [c[f'{k}_m{m}']['fail2'] for m in (10, 20, 50)]
    # consistency with the stored Diag / Full ratios
    for i, m in enumerate((10, 20, 50)): assert abs(c[f'{k}_m{m}']['M4'] / c[f'{k}_m{m}']['oracle'] - t3[k]['full'][i]) < 1e-9 and abs(c[f'{k}_m{m}']['fail4'] - t3[k]['fail'][i]) < 1e-9
    L.append(f"{g} & " + ' & '.join(f'{x:.2f}' for x in t3[k]['diag'] + com + t3[k]['full']) + ' & ' + ' & '.join(f'{x:.1f}' for x in cf + t3[k]['fail']) + r' \\')
open(ROOT + 'paper/tab/mcal.tex', 'w').write("\\begin{tabular}{lccccccccccccccc}\n\\toprule\n & \\multicolumn{3}{c}{Diag / Oracle} & \\multicolumn{3}{c}{Common / Oracle} & \\multicolumn{3}{c}{Full / Oracle} & \\multicolumn{3}{c}{Common $>2\\times$Or.\\ (\\%)} & \\multicolumn{3}{c}{Full $>2\\times$Or.\\ (\\%)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\\cmidrule(lr){14-16}\nModel & $m{=}10$ & 20 & 50 & 10 & 20 & 50 & 10 & 20 & 50 & 10 & 20 & 50 & 10 & 20 & 50 \\\\\n\\midrule\n" + '\n'.join(L) + "\n\\bottomrule\n\\end{tabular}\n")
print('\n'.join(L))
