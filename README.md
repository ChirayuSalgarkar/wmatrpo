Reference implementation of W-MATRPO

## Install

```bash
pip install -r requirements.txt
```

## Reproduce tables

```bash
# Unified comparison — IPPO / MAPPO / HAPPO / HATRPO / HATRPO+CAATR /
# W-MATRPO (fixed radius) / W-MATRPO+CAATR, across N ∈ {3,5,7,9}
python -m wmatrpo.scripts.baselines \
    --algorithms ippo mappo happo hatrpo hatrpo_caatr wmatrpo_fixed wmatrpo \
    --agent-counts 3 5 7 9 --seeds 0 1 2 --n-iterations 4000 --out runs/main

# Basin-gap
python -m wmatrpo.scripts.basingap_compare \
    --ks 0.5 1.0 1.5 2.0 --strategies fixed greedy weighted caatr \
    --seeds 0 1 2 --n-iterations 2500 --out runs/basingap
```

## Single run

```bash
python -m wmatrpo.scripts.train --config configs/diffgame_3agent.yaml
```



## Layout

```
wmatrpo/
  algorithm.py    Algorithm 1 (sequential + IS)
  dual_solver.py  Theorem 1 + Remark 1 + Corollary 1
  caatr.py        Algorithm 2 (CAATR adaptive radius)
  allocation.py   Fixed / Greedy / Weighted radius rules
  policy.py       Gaussian policy + W₁
  critic.py       centralized V / Q networks
  env.py          differential game
  hatrpo.py happo.py ippo.py mappo.py   comparison algorithms
  scripts/        baselines.py, basingap_compare.py, train.py
  tests/          the five checks above
```
