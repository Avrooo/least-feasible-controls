# Least feasible controls: code and data

Code and data for the manuscript

> S. S. Avro, *Structural Characterization of Least Feasible Controls in State-Constrained Positive Bilinear Systems*, 2026.

The paper asks when one feasible control minimizes the cumulative control effort at every time simultaneously. The scripts illustrate the constructions on small networks. They are not part of the proofs.

## Quick start

Python 3.10 or later is needed.

```bash
pip install -r requirements.txt
python run_all.py
```

This runs all scripts, writes new figures and data to `output/`, and compares the numbers with the reference values. It ends with `All checks passed.` and takes about a minute or less.

## Contents

| Path | What it does | Where in the paper |
|---|---|---|
| `src/reproduce.py` | Computes all figures and the data of Table 2 | Figures 1–6, Table 2, Example 3.4, Section 6 |
| `src/verify_identities.py` | Checks three identities by computer algebra for four nodes | Equations (4.5), (4.6), (4.13) |
| `src/minimum_example.py` | Computes two feasible controls whose minimum is infeasible | Remark 4.6 |
| `run_all.py` | Runs everything and checks the results | |
| `results/figures/` | The figures as they appear in the paper (PDF) | Figures 1–6 |
| `results/table2.csv` | Reference data at full precision | Table 2 |

The scripts also run on their own, for example `python src/reproduce.py my_folder`.

## Columns of `table2.csv`

| Column | Meaning |
|---|---|
| `damping` | `unequal` is κ = (1, 0.2, 1); `equal` is κ = (1, 0.2, 0.2) |
| `eps` | Pulse size ε |
| `D` | Difference of cumulative effort from riding at T = 60, nonlinear system |
| `D_over_eps` | `D` / ε |
| `Dlin_over_eps` | The same quantity from the linearized equations (4.12), divided by ε |
| `remainder_over_eps2` | (`D` − linearized value) / ε² |
| `max_x1_minus_1` | Largest value of x₁ − 1 on the output grid; positive would violate the limit |
| `release_end` | Time at which the release phase ends |
| `Gmin`, `Gmax` | Smallest and largest control value used |

The file has one more pulse size, ε = 0.00125, than Table 2.

## Method

Differential equations are integrated with SciPy's DOP853. The relative and absolute tolerances are 1e-11 and 1e-13 in `reproduce.py`, and 1e-12 and 1e-14 in `minimum_example.py`. Integration restarts at every switching time. No random numbers and no external data are used.

Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, pandas 3.0.5 and SymPy 1.14.0.

## AI use

The code was written with the help of Claude (Anthropic). The author is responsible for its content.

## Citation

See `CITATION.cff`, or use "Cite this repository" on GitHub.

## License

Code and data: MIT, see `LICENSE`.
