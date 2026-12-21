import json, numpy as np
print("MSE / oracle, [deviation is a bias of J | deviation is part of the truth]")
for l, g in (('L6', 'G5'), ('L1', 'G1')):
    for v in (0.1, 0.25, 0.5, 1.0):
        R = json.load(open(f'hg_{l}_v{v}.json'))['rows']; M = lambda k: np.mean([r[k] for r in R]); q = lambda k: f"{M(k+'1')/M('o1'):.2f} | {M(k+'2')/M('o2'):.2f}"
        print(f"{g} v={v:<4} n={len(R)}: Full {q('F')}   P_U {q('U')}   P_J {q('J')}   hedge {q('H')}   || Delta^2: identified {M('delta2'):.4f}, empirical {M('emp'):.4f}; J1-U1 {M('J1')-M('U1'):.4f}  U2-J2 {M('U2')-M('J2'):.4f}; hedge excess over the right predictor: {M('H1')-M('U1'):.4f}, {M('H2')-M('J2'):.4f} (Delta^2/4 = {M('delta2')/4:.4f}); oracle {M('o1'):.4f} {M('o2'):.4f}")
