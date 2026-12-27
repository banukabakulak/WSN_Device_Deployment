# WSN_Device_Deployment

Code for the article *Hardware-Aware Joint Deployment and Configuration of Heterogeneous
Wireless Sensor Networks for Remote Monitoring* (revised version, IEEE Internet of Things
Journal, manuscript IoT-70993-2026).  It implements

* **CNAD** – the centralized MILP (constraints F1–F8, Sec. S-II of the supplement),
* **DeNAD** – the decomposition GD → SD → NTD → RD → CF → NMD/NBD with the repair loop
  (Sec. S-III),
* **Greedy** – the heuristics G-GD … G-NBD (Algorithms S1–S7, Sec. S-IV),
* a feasibility checker that verifies every constraint of the model on a returned design,
* the experiments of Sec. V: method comparison, trade-off/sensitivity grid,
  targeted-failure study and high-rate payload study.

The earlier code of the first submission is in
[banukabakulak/WSN_deployment](https://github.com/banukabakulak/WSN_deployment) and is
left unchanged.

## Installation

```bash
python -m pip install -r requirements.txt
# optional, needed for the runs reported in the article:
python -m pip install cplex        # or use the CPLEX Python API of a full CPLEX install
```

The MILPs are built in a small solver-independent layer (`nad/milp.py`) and solved either
with **HiGHS** (`--solver highs`, open source, default) or **IBM ILOG CPLEX**
(`--solver cplex`).  The CPLEX Community Edition from PyPI is limited to 1000 variables and
constraints, so for the article's instances a full (e.g. academic) CPLEX licence is needed.

## Layout

| path | content |
|---|---|
| `nad/params.py` | hardware catalogue with datasheet values and the conversions (S102)–(S104) |
| `nad/instance.py` | instance generator (demo, S, M, L regions), link sets, coverage |
| `nad/milp.py` | sparse MILP model, HiGHS and CPLEX back ends, warm starts |
| `nad/cnad.py` | CNAD model and its restrictions used by RD and CF |
| `nad/denad.py` | DeNAD stages and driver |
| `nad/greedy.py` | Greedy heuristics |
| `nad/design.py` | design representation and the constraint checker |
| `nad/failures.py` | random, targeted and energy-driven failure evaluation |
| `experiments/run.py` | experiment driver (resumable JSONL output) |
| `experiments/report.py` | LaTeX tables and figures from the JSONL files |
| `tests/` | small regression tests |

## Reproducing Sec. V

```bash
# method comparison, 10 seeds per size, 300 s per method and instance
python experiments/run.py compare --sizes S40 S60 S80 M100 M150 M200 L200 L250 L300 \
       --seeds 0-9 --budget 300 --solver cplex --threads 1
# illustrative instance D (Fig. 3)
python experiments/run.py demo --solver cplex
# trade-offs: (lambda, gamma), hop bound delta, balance epsilon
python experiments/run.py tradeoff --instance M150 --seeds 0-4 --solver cplex --methods DeNAD Greedy
# targeted failures (RND, RTR-1, GW-1, articulation points, energy) for lambda/gamma = 1/1, 2/2, 2/1
python experiments/run.py failures --instance M150 --seeds 0-4 --solver cplex --trials 100
# high-rate payloads (x1, x10, x30, x100)
python experiments/run.py highrate --instance S60 --seeds 0-4 --solver cplex
python experiments/report.py --res results --out report
```

Every run appends one line to `results/<experiment>.jsonl`; finished keys are skipped, so an
interrupted campaign is resumed by repeating the command.  Each line holds the cost, its
breakdown, the checker's verdict, hop and utilization statistics, solver status and bound,
the DeNAD stage profile, and the full design.

## Default setting

δ = 5 hops, λ = γ = 1, balance ε = 1.0 (no gateway serves more than twice the mean load),
transceivers T1 = EFR32MG21, T2 = nRF52840, T3 = MGM210PA32 (+20 dBm), routers and actuator
radios XBee3 Zigbee, all with the values and sources listed in `nad/params.py` and in
Table S-XI of the supplement.  Ranges are derated planning values, not datasheet line-of-sight
figures.

## Licence

See `LICENSE`.
