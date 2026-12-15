# Network position and reaction essentiality

Re-analysis of Kim et al. 2019 (BMC Bioinformatics 20:328), Fig. 3: do network position metrics add information about FBA-predicted reaction essentiality beyond in- and out-degree?

- `code/cascade.py` is a Python port of the authors' `cascade/cascade.m`.
- `code/essentiality_reactions.py` builds `results/reaction_table.csv` from the BiGG models (`data/v2019/`) and the paper's supplement (`data/`). It takes about 8 minutes.
- `code/essentiality_figures.py` reads `results/reaction_table.csv` and creates the figures and tables in `results/final/`.

Run in order with `pixi run python code/<script>.py`.
