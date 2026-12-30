#!/usr/bin/env python3
"""Convert a LLAMA_MOE_CACHE_TRACE file to the simple format simcache.py reads."""
import sys, array, importlib.util
spec = importlib.util.spec_from_file_location('tune', sys.argv[1]); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
n_layer, k, groups, recs = t.read_trace(sys.argv[2]); a = array.array('h')
for il, n_used, ids in recs:
    ids = list(ids)
    for i in range(0, len(ids), n_used): a.extend([0, 1 if len(ids) == n_used else 0, il, *ids[i:i+n_used]])
open(sys.argv[3], 'wb').write(a.tobytes()); print('layers', n_layer, 'k', k, 'records', len(recs))
