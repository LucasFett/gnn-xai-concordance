#!/usr/bin/env python
"""Roda run.py em vários processos paralelos e mostra o progresso. Retomável.

    python run_all.py --workers 8
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "src"))
from gnnxai import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--mask-degree", action="store_true", help="análise de sensibilidade")
    a = ap.parse_args()
    extra = ["--mask-degree"] if a.mask_degree else []
    cfg = config.Config()
    total = len(cfg.biases) * len(cfg.archs) * len(cfg.model_seeds)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    procs, logs = [], []
    for i in range(a.workers):
        log = open(out / f"log{i}.txt", "a", encoding="utf-8")
        logs.append(log)
        procs.append(subprocess.Popen(
            [sys.executable, str(HERE / "run.py"), "--out", str(out),
             "--shard", f"{i}/{a.workers}", *extra], stdout=log, stderr=subprocess.STDOUT, env=env))
        time.sleep(2)  # evita disputa na escrita do config.json
    start = time.time()
    try:
        while any(p.poll() is None for p in procs):
            done = len(list((out / "per_model").glob("*.csv")))
            print(f"{done}/{total} modelos | {(time.time() - start) / 60:.0f} min", flush=True)
            time.sleep(60)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for log in logs:
            log.close()
    failed = [i for i, p in enumerate(procs) if p.returncode != 0]
    done = len(list((out / "per_model").glob("*.csv")))
    if failed or done < total:
        sys.exit(f"Incompleto ({done}/{total}). Veja {out}/log*.txt dos processos {failed}.")
    print(f"Completo: {total} modelos. Agora rode: python analyze.py")


if __name__ == "__main__":
    main()
