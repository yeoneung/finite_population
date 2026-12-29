# Memory requirements for robust command governors under finite-population overload constraints

**Hyuk Jun Kweon and Yeoneung Kim**

This repository contains the numerical inputs, implementations, checks and paired observations for the paper. All data are synthetic. The table and figure numbers below follow the current manuscript.

| Paper | Data or implementation | Reproduction |
| --- | --- | --- |
| Section 6.2 and Appendices A–C | [154 certified cells](certified_cells.csv), [summary](certificate.json) | [check_results.py](check_results.py), [short_lists.py](registers/short_lists.py) |
| Sections 4–6.4 | [Single and double requests](registers/check_profile.py), [worked examples](registers/check_arrivals.py) | [Grid bounds](registers/register_constants.py) |
| Theorem 6 and Appendix H | [46 deterministic tests](registers/check_handover.py) | Ten disjoint index ranges at one of two updates |
| Propositions 7–9 | [Uniform rule](registers/check_history.py), [joint rule](registers/sixbit.py), [time schedule](registers/check_caps.py) | [Joint risk check](registers/check_six_risk.py) |
| Table 1 and [Figure 1](delivery.pdf) | [Simulation means](simulation.csv), [paired statistics](simulation.json) | [check_results.py](check_results.py), [figure.py](figure.py) |
| Section 7.3 and [Figure 2](registers/registers.pdf) | [Register results](registers/registers.csv), [second implementation](registers/finite_memory.csv) | [check_tables.py](registers/check_tables.py), [plot_registers.py](registers/plot_registers.py) |
| Table 2 and Appendix F | [Paired observations](registers/paired.npz), [MPC and governors](registers/vertex_mpc.py) | [verify_actions.py](registers/verify_actions.py) |

## Scope and expected checks

The memory bounds apply to governors that preserve the response comparisons on eligible histories. Group B uses the interval [0.4492, 1.1708] and eight updates. Only the index counts toward the bit budget, and the online rules assume exact real arithmetic. At command tolerance 0.07 one request of unknown time and size needs four values for uniform accuracy and two for joint success at 95%. If the only call is known to come at update seven, the minimum available amount exceeds the actuator limit. Two arbitrary initial requests require exactly six values under either criterion. For eight arbitrary requests the bounds are 10–128 values for uniform accuracy and 10–64 for the joint criterion.

For the first two requests, both criteria require exactly six values throughout [0.0615, 0.07004) and exactly three bits throughout [0.0466, 0.0875). The interval calculations in `check_profile.py` certify these ranges. For persistent demand, `verify_actions.py` checks that all 16,000 unrounded commands on the two meshes are below the actuator limit. The record stays at zero, so Pointwise and Unrounded share a row in Table 2.

The calculation with lower endpoint zero in `check_profile.py` is a separate sensitivity test. The historical JSON fields `table2` and `table3` in `certificate.json` store the certificate summary and an auxiliary single-step calculation. For the paired experiment in Table 2 use `registers/paired.npz`.

## Check the supplied results

Use Python 3.12 in a fresh environment. Keep assertions enabled. Run from the repository root. The dot in several commands selects the directory containing the baseline files.

```sh
python -m pip install -r requirements.txt
python -B check_results.py
python -B registers/check_tables.py .
python -B registers/check_profile.py
python -B registers/check_arrivals.py
python -B registers/check_handover.py
python -B registers/register_constants.py
python -B registers/check_history.py
python -B registers/sixbit.py
python -B registers/check_six_risk.py .
python -B registers/check_caps.py
python -B registers/short_lists.py .
python -B registers/verify_actions.py
python -B registers/vertex_mpc.py --read --output registers/paired.npz
```

The register checks use Arb intervals or exact rational arithmetic for proof constants. Floating-point tests check implementations. In the six-bit rule the 447 regular rows are fixed data, and only the current index persists. To export them in the order G, Q, A, W use `python -B registers/sixbit.py --output rows.json`.

## Regenerate the inputs and figures

Work on a copy because these scripts overwrite results. Reduce the worker counts on machines with limited memory.

```sh
python -B certificate.py
python -B identity_checks.py
python -B window_check.py
python -B simulation.py 5
python -B figure.py
python -B check_results.py
python -B registers/finite_memory.py 4
python -B registers/registers.py 5
python -B registers/check_tables.py .
python -B registers/plot_registers.py
python -B registers/test_history_paths.py 5
python -B registers/vertex_mpc.py --workers 5 --paths 1000 --output new.npz
python -B registers/vertex_mpc.py --read --output new.npz
```

- The cell calculation uses 101 levels for the common displacement. The file [excluded_pairs.csv](excluded_pairs.csv) records a separate intercept screen, with 779 candidate pairs in each of two witness cells. It only rules out candidates for that calculation.
- Table 1 uses the 1024-step simulation means. The same Brownian inputs supply the 512-step runs by summing adjacent increments. The label `switching` denotes state-dependent requests. Table 1 and Figure 2 use the baseline factor 0.79.
- For Table 2 the array `data` has axes (path, mesh, statistic, controller) with 1000 paths and 1024- and 512-step meshes. Its 13 statistics are the maximum observed count, the global stop indicator, fallback count, input energy, loss and eight commands. The array `labels` identifies request and controller. Overload counts on these meshes are descriptive. The continuous-time bounds use the analytical calculations.
- Data S1 contains the same checks in a standalone layout. There the baseline scripts are in `baseline/` and the register files are at the top level. Follow its README.txt for paths.
