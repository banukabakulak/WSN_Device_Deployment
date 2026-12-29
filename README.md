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

## Reproducing all results (macOS with CPLEX 22.1.1)

**1. Python 3.10 environment.** The CPLEX 22.1.1 Python API supports Python 3.7–3.10, so use a
separate 3.10 environment (here with Miniforge/conda):

```bash
conda create -n nad python=3.10 -y && conda activate nad
git clone https://github.com/banukabakulak/WSN_Device_Deployment.git && cd WSN_Device_Deployment
python -m pip install -r requirements.txt
```

**2. Connect CPLEX** (path of the default installer location; `3.10` is the Python version):

```bash
cd /Applications/CPLEX_Studio2211/cplex/python/3.10/arm64_osx && python setup.py install && cd -
python experiments/check_cplex.py        # must report a full licence (not the Community Edition)
python -m pytest -q tests                # two quick checks with HiGHS
```

**3. Run the campaign.** One command runs every experiment, each job single-threaded with a
300 s budget per method and instance, keeps the Mac awake and writes the tables at the end:

```bash
bash experiments/campaign.sh 6          # 6 parallel jobs; use about (number of cores - 2)
```

Progress: `tail -f results/logs/*.log`; finished lines: `wc -l results/*.jsonl`.  The script can be
stopped (Ctrl-C) and started again; finished instances are skipped.  Expected wall-clock time with 6
jobs is roughly 3–5 hours (the L instances dominate; each CNAD run stops after 300 s).

| job | experiment | article |
|---|---|---|
| `compare_S`, `compare_M1..3`, `compare_L1..3` | 4 methods × 10 instances per size, S40–L300 | Table V, Fig. S1, Fig. S2, Table S-XII |
| `demo` | instance D | Fig. 4, Sec. V-B |
| `tradeoff` | λ/γ, δ, ε grid on M150 (5 instances) | Sec. V-D, Table S-XIII |
| `failures` | RND, RTR-1, GW-1, AP, ENG on M150 (5 instances) | Table VI, Table S-XI |
| `highrate` | payload ×1…×300 on S60 (5 instances) | Table S-XIV |

**4. Tables and figures.** `experiments/campaign.sh` finally runs

```bash
python experiments/report.py --res results --out report
python experiments/plot_designs.py --res results/demo.jsonl --out report/fig_demo.pdf
```

which write the body rows of Tables V, VI, S-XI–S-XIV (`report/tab_*.tex`), Figs. 4, S1, S2
(`report/fig_*.pdf`) and `report/summary.txt` with the numbers quoted in the text (gap ranges,
cost increases, cascade sizes, instance D).  Single experiments can also be run directly, e.g.
`python experiments/run.py compare --sizes M150 --seeds 0-9 --solver cplex --budget 300`.

Without CPLEX, replace `SOLVER=cplex` by `SOLVER=highs bash experiments/campaign.sh` and skip the
licence check (the HiGHS pilot results of the submitted revision are in `results/pilot/`).

## Default setting

δ = 5 hops, λ = γ = 1, balance ε = 1.0 (no gateway serves more than twice the mean load),
transceivers T1 = EFR32MG21, T2 = nRF52840, T3 = MGM210PA32 (+20 dBm), routers and actuator
radios XBee3 Zigbee, all with the values and sources listed in `nad/params.py` and in
Table S-VII of the supplement.  Ranges are derated planning values, not datasheet line-of-sight
figures.

## Licence

See `LICENSE`.
