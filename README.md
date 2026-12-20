# LEO NTN HD-FDD Beam--Slot Allocation

DeepSeek, Gemini and GPT carried out the primary work for the technical report. Yuan Xia provided assistance.

Research prototype and reproducible experiment suite for joint downlink/uplink beam--slot allocation and cross-pattern transition in regenerative LEO NTN HD-FDD systems.

## Report editions

- **[HTML technical report (GitHub Pages)](https://xiayuan-sam.github.io/TR-leo-ntn-beam-slot-allocation/)** — linked table of contents, MathJax equations, responsive tables, and direct links back to this repository, `results/` and the PDF.
- [English technical report PDF](technical_report/main.pdf)
- [Reproducible experiment code and data](https://github.com/Xiayuan-Sam/TR-leo-ntn-beam-slot-allocation)

The HTML edition is the entry page of the report site (`docs/index.html`) and every page header, footer and code/data section links back to this repository. The repository tracks the compiled PDF and the generated `docs/` site; LaTeX sources are not distributed.

## Environment

The revised report was measured using system Python 3.14.4 on Linux. For a fresh pip environment, use Python 3.12 or 3.13 with compatible wheels. Install dependencies with:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Base package versions are pinned for the revised experiments in `requirements.txt`. The code uses NumPy, SciPy (HiGHS MILP/LP), NetworkX, and Matplotlib. Set `OPENBLAS_NUM_THREADS=1` when reproducing timing results.

The Makefile prefers an executable local virtual environment and otherwise uses python3. Set PYTHON to override it. Both BLAS and OpenMP are limited to one thread. The original dependency list is retained in requirements-v1.0.txt.

The repository distributes the compiled report PDF. If you have the LaTeX sources locally, run `make report` to rebuild it using Tectonic. The fallback requires Pandoc, LibreOffice Writer and Python lxml.

The full-pass control and exchange arms must start with identical schedules and ACK certificates. Each method pays for geometry, steady verification, selection and any entry planning. A service pass and a timing miss are independent outcomes. Historical mixed-policy full_pass_313.csv is retained separately. The current quota baseline is full_pass_313_quota.csv.

## Module map

| File | Role |
| --- | --- |
| `ntn_geometry.py` | Spherical-Earth geometry, elevation/RTT envelope, guard bands, K1/K2/DCI/ACK windows, interference graph, defaults and scenario builder. |
| `verifier.py` | Independent verifier for C1--C9 and optional steady C10, ACK certificate checking and max-flow fallback, objective metrics. |
| `milp_solver.py` | Exact MILP benchmark with clique tightening, exact ACK network-flow auxiliary variables, optional fixed pattern, fairness/fairness-floor modes. |
| `heuristic_solver.py` | Incremental state, common-channel placement, coupled burst packing, naive greedy, CBH-ALNS, min-service greedy, warm-start repair. |
| `budgeted_service_solver.py` | Shared service quota construction, dynamic exponential-barrier filling, same-slot 1-to-k exchange repair. |
| `schedule_transition.py` | Absolute-slot boundary verification and transition planning (gap/silence + retained-traffic tables). |
| `run_large_pass_experiment.py` | 313-beam full-arc experiment, online/budgeted selection, airtime upper bound. |
| `run_sensitivity_experiments.py` | Stronger baselines on representative epochs, multi-parameter sensitivity, small exact MILP benchmark. |
| `run_p1_experiments.py` | Multi-seed statistics, transition-optimization benchmark, guard/interference robustness experiments. |
| `plot_sensitivity_results_en.py` | Plot sensitivity results. |
| `test_beam_slot_allocation.py` | 30 regression and fuzz tests. |

## Quick reproduction

One-command reproduction for tests, baselines, sensitivity and P1 experiments:

```bash
./reproduce_all.sh
```

Or use the Makefile targets (see `Makefile`):

```bash
make test
make sensitivity
make p1
make full-pass-quota
make full-pass-baselines
make full-pass-final
make pricing
make all
make html   # requires local LaTeX sources; rebuilds docs/ for GitHub Pages
```

Individual commands:

```bash
# Core regression tests
.venv/bin/python -m unittest test_beam_slot_allocation -v

# Final 313-beam full-arc experiment (includes slot exchange ablation)
OPENBLAS_NUM_THREADS=1 .venv/bin/python run_large_pass_experiment.py --budget-ms 1000

# Stronger baselines + sensitivity + exact small benchmark
.venv/bin/python run_sensitivity_experiments.py --output-dir results --budget-ms 1000 --lns-ms 250 --exact-time-s 5
.venv/bin/python plot_sensitivity_results_en.py

# Full-arc stronger baselines (125 epochs)
OPENBLAS_NUM_THREADS=1 .venv/bin/python run_large_pass_experiment.py --methods interleaved_service,multistart_service --no-candidate-optimal --skip-plot --stem full_pass_313_strong_baselines

# P1: multi-seed, transition optimization, robustness
.venv/bin/python run_p1_experiments.py --output-dir results

# Small exact 7-beam benchmark
.venv/bin/python run_min_service_benchmarks.py --milp-time-s 10

```

## Key output files

| File | Content |
| --- | --- |
| `results/full_pass_313_budget.csv` | Per-epoch full-arc results for budgeted service and local exchange methods. |
| `results/full_pass_313_budget.png` | Full-arc throughput, service and runtime comparison. |
| `results/sensitivity_313.csv` | Per-epoch/per-method sensitivity rows (12 parameter scenarios x 5 representative epochs x 6 methods). |
| `results/sensitivity_summary.csv` | Aggregated sensitivity table. |
| `results/sensitivity_exact_small.csv` | 7-beam exact MILP and heuristic comparison. |
| `results/full_pass_313_strong_baselines.csv` | Full-arc interleaved/multi-start quota baseline results. |
| `results/multiseed_313.csv`, `results/multiseed_summary.csv` | Multi-seed representative-epoch statistics. |
| `results/transition_optimization.csv` | Conservative/fine/restored transition plans on three epoch boundaries. |
| `results/robustness_313.csv`, `results/robustness_summary.csv` | Guard-margin, TA-bias and interference-scaling robustness results. |
| `results/large_pass_pricing_bounds.csv` | Column-generation pricing upper-bound trials. |

## HTML report and GitHub Pages

The GitHub Pages site is published from the `/docs` folder on the `main` branch. Enable it once under **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs`**. The site URL is:

<https://xiayuan-sam.github.io/TR-leo-ntn-beam-slot-allocation/>

To rebuild the HTML report after changing the LaTeX sources locally:

```bash
python3 technical_report/build_html.py --source-dir /path/to/technical_report
# or, when technical_report/main.tex is present:
make html
```

The generator expands the LaTeX inputs, numbers sections/equations/figures/tables, renders algorithms and tables, copies the figures and PDF into `docs/assets/`, and writes a self-contained `docs/index.html` with links to this repository and the `results/` directory.

See the [HTML report](https://xiayuan-sam.github.io/TR-leo-ntn-beam-slot-allocation/) or [PDF technical report](technical_report/main.pdf) for the full data dictionary, parameter defaults, constraint definitions, complexity analysis and experimental methodology.
