# ORIM

Code for ORIM, including RILS and the comparison baselines.

## Build

You need Make, CMake 3.16 or later, and a C++17 compiler. From this directory, run:

```bash
make
```

This builds with `-O3 -DNDEBUG`. No test files are needed.

The executables are:

- `build/orim`: main solver
- `build/convert_graph_bin`: convert a text graph to binary format
- `build/generate_opinion`: generate an initial opinion vector

RIS-Greedy's default `dense_direct` backend also needs LAPACKE and BLAS development
libraries. CMake enables it when both are found. Without them, RILS and the other
baselines still build, and RIS-Greedy can use its `pcg` backend instead.

The bundled `rchol/` solver has its own license; see [rchol/LICENSE](rchol/LICENSE).

## Data Format

Put each dataset in its own folder:

```text
dataset/<dataset_name>/<dataset_name>.txt
dataset/<dataset_name>/<dataset_name>.bin
dataset/<dataset_name>/<dataset_name>.opinion.txt
```

The text graph format is:

```text
# <number_of_nodes> <number_of_edges>
u v
...
```

Each edge `u v` is directed and means that node `u` can influence node `v`.
Node IDs are zero-based unsigned integers.

The solver reads the `.bin` file. For a new text graph, convert it once:

```bash
./build/convert_graph_bin \
  --input_txt dataset/congress/congress.txt \
  --output_bin dataset/congress/congress.bin
```

## Quick Start

The included `congress` dataset is ready to run:

```bash
./build/orim \
  --dataset_root dataset --dataset_name congress \
  --excel_output_dir results/congress_test \
  --excel_run_file results/congress_test/run_results.csv \
  --excel_round_file results/congress_test/rils_round_logs.csv \
  --algorithm rils --cascade_model ic --edge_prob_mode wc --penalty_type pol \
  --opinion_file dataset/congress/congress.opinion.txt \
  --tau 0.5 --k 2 --eps 20 --delta 0.1 --eta 0.1 --lam 10 \
  --rr_sigma_cap 100000 --pair_rr_cap 100000 \
  --eval_mc 500 \
  --linear_solver_backend rchol_pcg \
  --seed 1
```

Results go to `run_results.csv`, with per-round progress in `rils_round_logs.csv`.
The final `sigma`, `phi`, and `rho` come from an independent forward Monte Carlo
evaluation controlled by `--eval_mc`.

This example caps the RR and pair-RR pools at 100,000 samples each. A run that stops
at the cap may not have the requested certificate; check the reported stop reason.
`--algorithm rils_linear` uses a linear surrogate for search and certification,
but still evaluates the full objective at the end.

## Baselines

Use `--algorithm baseline` and choose a `--baseline_name`: `tu_neumann_greedy`
(RIS-Greedy), `im_opimc` (OPIM-C), `top_outdegree` (TOD), `random`, `greedy_rho`,
`localsearch_rho_nocert` (LS), or `sa_rho` (SA).

For example, to run RIS-Greedy on Congress:

```bash
./build/orim \
  --dataset_root dataset --dataset_name congress \
  --excel_output_dir results/congress_ris_greedy \
  --algorithm baseline --baseline_name tu_neumann_greedy \
  --cascade_model ic --edge_prob_mode wc --penalty_type pol \
  --opinion_file dataset/congress/congress.opinion.txt \
  --tau 0.5 --k 2 --eps 20 --delta 0.1 --eta 0.1 --lam 10 \
  --baseline_arg num_samples=10000 --baseline_arg weight_backend=dense_direct \
  --eval_mc 500 --linear_solver_backend rchol_pcg --seed 1
```

Here, `num_samples` is the number of fixed pair-RR samples, not forward simulations.
For a larger graph, or without LAPACKE/BLAS, change `weight_backend=dense_direct`
to `weight_backend=pcg`. Both keep the quadratic term; the PCG version computes
only the columns needed by the samples. There is no automatic backend switch.

The certification ablation uses `--baseline_name rils_search_nocert`. Its fixed
pools are set with `--baseline_arg rr_sigma_samples=N` and
`--baseline_arg pair_rr_samples=M`. It allows up to `10*k` successful swaps by
default; use `--baseline_arg max_swaps=N` to change this limit (`0` removes it).

## Opinion Generation

To generate opinions for a new dataset:

```bash
./build/generate_opinion \
  --dataset_root dataset \
  --dataset_name congress \
  --dist exp \
  --seed 1 \
  --output_opinion dataset/congress/congress.opinion.txt
```

Supported distributions are `exp`, `uniform`, and `three_bin`.
