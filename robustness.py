#!/usr/bin/env python
"""Contraste b = 0,9 menos os demais vieses, e robustez sem PGExplainer. Rode após analyze.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd

from analyze import cube_of, md
from gnnxai import stats
from gnnxai.explain import EXPLAINERS

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
df = pd.read_csv(out / "tables" / "instances.csv.gz")
sets = {"todos": EXPLAINERS,
        "sem_aleatorio": [e for e in EXPLAINERS if e != "Random"],
        "sem_aleatorio_sem_PG": [e for e in EXPLAINERS if e not in ("Random", "PGExplainer")]}
keys = ["tau_fid_vs_ref", "W"]
rows = []
for name, explainers in sets.items():
    cubes = [cube_of(df[np.isclose(df.bias, 0.9) == high], explainers) for high in (False, True)]
    rng = np.random.default_rng(0)
    n_inst = cubes[0].shape[1]

    def stat(cube, models, inst):
        r = [stats.agreement(cube[s][inst].mean(0)) for s in models]
        return np.array([np.nanmean([x[k] for x in r]) for k in keys])

    point = [stat(c, range(len(c)), slice(None)) for c in cubes]
    diffs = []
    for _ in range(1000):
        inst = rng.integers(n_inst, size=n_inst)
        low, high = [stat(c, rng.integers(len(c), size=len(c)), inst) for c in cubes]
        diffs.append(high - low)
    lo, hi = np.quantile(diffs, [0.025, 0.975], axis=0)
    for i, k in enumerate(keys):
        rows.append(dict(explicadores=name, estatistica=k, b_menor_que_09=point[0][i],
                         b_09=point[1][i], diferenca=point[1][i] - point[0][i],
                         ic_baixo=lo[i], ic_alto=hi[i]))
table = pd.DataFrame(rows)
table.to_csv(out / "tables" / "contrast_b09.csv", index=False)
(out / "CONTRAST.md").write_text("# b = 0,9 contra b < 0,9 (análise exploratória, pós hoc)\n\n"
                                 + md(table) + "\n", encoding="utf-8")
print(md(table))
