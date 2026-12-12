# Preliminary CPU checks behind Table 3 and Fig. 5

The paper's missing/extraneous tables (Table 3, and Table 8 in the appendix) and its fragment-count figure (Fig. 5) hold
**preliminary** numbers, marked in red in the PDF: small samples scored on a CPU with the public checkpoint
(`best.pt`, epoch 256 as stored), not with the reported epoch-339 model. Notebook 7 runs both tests at full size
(Section 3 "Missing and extraneous fragments", Section 4 "For the paper: part accuracy against the number of
fragments") and writes the files that replace these.

* `robustness.py`, `run_robust.py`: GARF's missing/extraneous protocol on V8's own dataset class (V8 unchanged);
  `robust_prelim.json` is its output for 60 held-out volume-constrained everyday assemblies of 5-17 pieces (55 with
  an extraneous variant). `fill_prelim.py` writes its means into `sections/results.tex`; `robust_table.py` writes
  the appendix table.
* `run_counts.py`: a stratified sample of the held-out everyday assemblies by number of pieces;
  `pieces_prelim.csv` is the input of `figures/src/make_pieces.py`.

Run from a checkout of V8 and a Breaking Bad copy, e.g.
`python3 run_robust.py V8 BB_ROOT best.pt out.json 60 0 DONOR_ROOT everyday_compressed`.
