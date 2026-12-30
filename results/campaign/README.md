# Results reported in the article (CPLEX 22.1.1, 300 s per method and instance, one thread)

Produced on a MacBook Air (Apple M2, 8 GB RAM) with `experiments/campaign.sh 4`, followed by
`experiments/redo_cnad.sh 4` (CNAD and CNAD-WS recomputed after the frame-count fix of (S28), and
DeNAD runs without a design repeated after the NTD fix). Each file may contain several lines per key;
the last line of a key is the valid one (this is what `experiments/report.py` uses).

    python experiments/report.py --res results/campaign --out report
    python experiments/plot_designs.py --res results/campaign/demo.jsonl --out report/fig_demo.pdf
