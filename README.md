# The value of command history under finite-population chance constraints

**Hyuk Jun Kweon and Yeoneung Kim**

This directory contains the Python code and numerical results for Tables 2–5 and Figure 1. Table 1 gives the design inputs. All inputs are synthetic. The calculations run locally without a manuscript, a separate research directory or a data download.

## Quick check

From this directory, run the following command with Python 3.12. It uses only the standard library and reads the supplied results.

```sh
python -B check_results.py
```

The check compares the printed entries of Tables 2–5 with the CSV and JSON files. It also checks record counts, interval endpoints, the candidate library, and the reported performance changes in Section 7. These changes are calculated from unrounded means. The script confirms the same displayed changes using the six-decimal means printed in Tables 4 and 5. To recompute the results, follow the steps below.

## Reproduce the results

The tested environment used 64-bit Python 3.12.10 on Windows. A virtual environment is recommended. The last argument of `simulation.py` sets the number of workers. Use 1 to reduce memory use. Keep assertions enabled and run without `-O` or `-OO`.

```sh
python -m pip install -r requirements.txt
python -B certificate.py
python -B identity_checks.py
python -B window_check.py
python -B simulation.py 3
python -B figure.py
python -B check_results.py
```

The scripts overwrite their output files in this directory. Run them in a copy to preserve the supplied results. The interval computation and simulation run independently. The figure reads the simulation CSV. Floating-point results, font rendering and PDF metadata can vary across platforms.

## Tables 2 and 3

- `design.py` constructs the 61 cells in A and 93 in B. It screens 41 × 19 candidate pairs per cell in floating point. The search shares the bisection results within each group.
- `enclosure.py` uses Arb through python-flint at 192-bit working precision. `certificate.py` checks each selected pair using rational cell vertices and 101 levels from 0.700 through 0.800. It generates `certified_cells.csv`. The columns `n,i,j` specify the parent square of side 1/n with lower left corner (i/n, j/n). The suffixes `_lb` and `_ub` denote lower and upper endpoints. Both endpoints in `risk_*` enclose the computed upper bound on risk. The same convention applies to `one_level_*`. Neither lower endpoint provides a lower bound on the true overload probability.
- At each larger trial intercept, the code checks all 779 pairs in one witness cell per group using Proposition 10. The 1,558 rows in `excluded_pairs.csv` give the grid step, stopping level and lower endpoint of the partial sum. This rules out the trial intercept for the specified certificate and design library. It does not establish physical infeasibility.
- `certificate.json` summarizes the bounds and the first-request example. Table 2 reports upper bounds rounded upward in percent. Table 3 uses command units.

## Tables 4 and 5 and Figure 1

- `simulation.py` uses 64 independent inputs per group with PCG64 seed material [15122026, group index, input index]. The group index is 0 or 1 and the input index runs from 0 through 63. The 13 request and rule combinations share the same input on both time meshes. Each 512-step increment sums two consecutive 1,024-step increments. There are 3,328 runs with 8,192 particles.
- `simulation.csv` contains 52 rows of averages. The 1,024-step rows supply the printed tables. The demand label `switching` denotes state-dependent requests. For persistent requests the `recursive` row is the greedy policy. `simulation.json` records input hashes, paired differences and win counts.
- `figure.py` recreates the vector plot `delivery.pdf`. Delivery is measured in normalized command units. These simulations compare performance. The continuous-time risk bounds are computed separately.

## Additional checks

`identity_checks.py` tests finite instances of Theorem 1, Proposition 2 and Proposition 10 using rational arithmetic. `window_check.py` checks the finite-horizon calculations in Corollary 5, including saturation. The analytic arguments are in the paper.
