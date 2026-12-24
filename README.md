# The value of command history under a fixed finite-population risk certificate

**Hyuk Jun Kweon and Yeoneung Kim**

This repository contains the code and numerical results for Tables 2–6 and Figures 1–2. Table 1 lists the design inputs. All inputs are synthetic. Run the commands below from the repository root with Python 3.12 and assertions enabled.

| Results | Data | Check or plot |
| --- | --- | --- |
| Tables 2–3 | [Certificate summary](certificate.json) and [cell bounds](certified_cells.csv) | [check_results.py](check_results.py) |
| Tables 4–5 and [Figure 1](delivery.pdf) | [Simulation means](simulation.csv) and [paired results](simulation.json) | [check_results.py](check_results.py), [figure.py](figure.py) |
| Table 6 and [Figure 2](registers/registers.pdf) | [Fixed register and time cap](registers/finite_memory.csv) and [paired register results](registers/registers.csv) | [check_tables.py](registers/check_tables.py), [plot_registers.py](registers/plot_registers.py) |

## Check the supplied results

These two checks use only the standard library. The dot in the second command points to the baseline files in the repository root.

```sh
python -B check_results.py
python -B registers/check_tables.py .
```

The first command checks the certificate, the simulation results and the reported percentage changes in Tables 2–5. The second matches the 64 group B input hashes against [simulation.json](simulation.json), compares 100 means from two implementations, and checks the register bounds and the reported changes at three and eight bits.

## Reproduce the calculations

The tested environment used 64-bit Python 3.12.10 on Windows. Install the pinned packages in a virtual environment. Use a fresh copy to preserve the supplied results, since the simulations and plotting scripts overwrite their output files. The integer after each simulation script sets the number of workers. Use 1 to reduce memory use.

```sh
python -m pip install -r requirements.txt
```

### Finite memory, the shorter level lists and the time-dependent cap

The [registers](registers/) directory contains the additional scripts and results in Data S1. The baseline files used by these scripts are already in the repository root.

```sh
python -B registers/register_constants.py
python -B registers/check_messages.py
python -B registers/short_lists.py .
python -B registers/check_caps.py
```

- [register_constants.py](registers/register_constants.py) uses interval arithmetic to check the constants in the command error and probability bounds.
- [check_messages.py](registers/check_messages.py) checks Theorem 5 on the 48 finite problems in the appendix by solving 8,352 linear programs.
- [short_lists.py](registers/short_lists.py) evaluates the five-level risk calculation for all 154 cells using the selected designs in [certified_cells.csv](certified_cells.csv).
- [check_caps.py](registers/check_caps.py) verifies the alternative schedule in Proposition 13 for group B.

### Table 6 and Figure 2

To redraw Figure 2 from the supplied CSV, run only the last command.

```sh
python -B registers/finite_memory.py 3
python -B registers/registers.py 4
python -B registers/check_tables.py .
python -B registers/plot_registers.py
```

[finite_memory.py](registers/finite_memory.py) simulates fixed grids, an unrounded controller and a time-dependent cap. [registers.py](registers/registers.py) compares fixed and time-dependent grids from zero to eight bits against the unrounded controller. Both scripts regenerate the same 64 noise inputs on two meshes. The checker compares the generated input hashes with each other and with the baseline. Figure 2 uses the 1,024-step rows for the baseline case.

### Tables 2–5 and Figure 1

```sh
python -B certificate.py
python -B identity_checks.py
python -B window_check.py
python -B simulation.py 3
python -B figure.py
python -B check_results.py
```

The interval calculation and the simulation run independently. Floating-point results, font rendering and PDF metadata can vary across platforms.

### Tables 2 and 3

- `design.py` constructs the 61 cells in A and 93 in B. It screens 41 × 19 candidate pairs per cell in floating point. The search shares the bisection results within each group.
- `enclosure.py` uses Arb through python-flint at 192-bit working precision. `certificate.py` checks each selected pair using rational cell vertices and 101 levels from 0.700 through 0.800. It generates `certified_cells.csv`. The columns `n,i,j` specify the parent square of side 1/n with lower left corner (i/n, j/n). The suffixes `_lb` and `_ub` denote lower and upper endpoints. Both endpoints in `risk_*` enclose the computed upper bound on risk. The same convention applies to `one_level_*`. Neither lower endpoint provides a lower bound on the true overload probability.
- At each larger trial intercept, the code checks all 779 pairs in one witness cell per group using Proposition 12. The 1,558 rows in `excluded_pairs.csv` give the grid step, stopping level and lower endpoint of the partial sum. This rules out the trial intercept for the specified certificate and design library. It does not establish physical infeasibility.
- `certificate.json` summarizes the bounds and the first-request example. Table 2 reports upper bounds rounded upward in percent. Table 3 uses command units.

### Tables 4 and 5 and Figure 1

- `simulation.py` uses 64 independent inputs per group with PCG64 seed material [15122026, group index, input index]. The group index is 0 or 1 and the input index runs from 0 through 63. The 13 request and rule combinations share the same input on both time meshes. Each 512-step increment sums two consecutive 1,024-step increments. There are 3,328 runs with 8,192 particles.
- `simulation.csv` contains 52 rows of averages. The 1,024-step rows supply the printed tables. The demand label `switching` denotes state-dependent requests. For persistent requests the `recursive` row is the greedy policy. `simulation.json` records input hashes, paired differences and win counts.
- `figure.py` recreates the vector plot `delivery.pdf`. Delivery is measured in normalized command units. These simulations compare performance. The continuous-time risk bounds are computed separately.

### Reading the baseline scripts

The original scripts retain the numbering from the earlier manuscript. The current design and simulation sections are 7 and 8. The bound for finite level lists is now Proposition 12. The private count is in Section 6.2.

[identity_checks.py](identity_checks.py) checks the response identity, cumulative delivery and refinement of the level lists using rational arithmetic. [window_check.py](window_check.py) checks the deterministic recursions and clipping for a single stored message in Section 4.2.
