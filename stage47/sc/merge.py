"""SADF_stage47: collect parts/ into f73_{TAG}_k{K}.json (format of stage18) and c2_{TAG}.json (format of stage26)."""
import json, os
for tag in ('AL', 'CO'):
    c2 = []
    for k in (0, 5, 8):
        if all(os.path.exists(f'../parts_sc/main_{tag}_k{k}_f{f}.json') for f in range(5)): json.dump(sum([json.load(open(f'../parts_sc/main_{tag}_k{k}_f{f}.json'))['rows'] for f in range(5)], []), open(f'f73_{tag}_k{k}.json', 'w'))
        if all(os.path.exists(f'../parts_sc/confirm_{tag}_k{k}_f{f}.json') for f in range(5)): c2 += sum([json.load(open(f'../parts_sc/confirm_{tag}_k{k}_f{f}.json'))['rows'] for f in range(5)], [])
    json.dump(c2, open(f'c2_{tag}.json', 'w')); print(tag, len(c2))
