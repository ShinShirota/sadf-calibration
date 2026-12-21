"""Names of the simulation models in the tables. The scripts and the stored results call the six bias covariances of the main simulations G1, ..., G6 (code names L1, L2b, L4, L5, L6, L3b);
the paper calls them BC1, ..., BC6, because G denotes a matrix there. This script, run last by make_tables.sh, renames them in paper/tab/*.tex. Running it twice changes nothing."""
import re, glob, os
here = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(here, 'tab', '*.tex'))):
    t = open(f).read(); u = re.sub(r'(?<![A-Za-z])G([1-6])(?![0-9A-Za-z_])', r'BC\1', t)
    if u != t: open(f, 'w').write(u)
