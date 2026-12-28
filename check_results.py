"""Check Section 6.2, Table 1 and the paired comparisons in Section 7.2. Standard library only."""

from pathlib import Path
import csv
import json
import math

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O or -OO so the checks are active.")


def read_csv(name):
    with (HERE / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_certificate():
    cert = json.loads((HERE / "certificate.json").read_text(encoding="utf8"))
    cells = read_csv("certified_cells.csv")
    pairs = read_csv("excluded_pairs.csv")
    assert cert["precision_bits"] == 192 and len(cells) == 154 and len(pairs) == 1558
    assert len({(r["group"], r["n"], r["i"], r["j"]) for r in cells}) == 154
    library = {(q / 100, L / 100) for q in range(20, 61) for L in range(135, 226, 5)}
    expected = {"A": (61, 1.210, 4.9667, 6.9291), "B": (93, 0.810, 4.9655, 5.2585)}
    assert [r["group"] for r in cert["table2"]] == ["A", "B"]
    for record in cert["table2"]:
        g = record["group"]
        selected = [r for r in cells if r["group"] == g]
        excluded = [r for r in pairs if r["group"] == g]
        assert len(selected) == record["cells"]
        assert len(excluded) == record["pairs"] == 779
        assert {(float(r["q"]), float(r["L"])) for r in excluded} == library
        assert all((float(r["q"]), float(r["L"])) in library for r in selected)
        assert all(float(r["v"]) == record["excluded"] for r in excluded)
        assert min(float(r["lower"]) for r in excluded) == record["min_lower"] > 0.05
        assert sum(float(r["step"]) == 0.001 for r in excluded) == record["fine_pairs"] == 6
        assert record["rho"] == 0.79 <= min(float(r["r_lb"]) for r in selected)
        for key, value in (("risk", "risk_upper"), ("one_level", "single_level_upper")):
            assert all(0 <= float(r[key + "_lb"]) <= float(r[key + "_ub"]) for r in selected)
            assert max(float(r[key + "_ub"]) for r in selected) == record[value]
        assert record["risk_upper"] < 0.05 < max(float(r["one_level_lb"]) for r in selected)
        rates = [
            math.ceil(1_000_000 * record[key]) / 10_000
            for key in ("risk_upper", "single_level_upper")
        ]
        assert rates == [record["all_levels_percent"], record["one_level_percent"]]
        assert (len(selected), record["v"], *rates) == expected[g]
    table = cert["table3"]
    lo, hi = table["shortfall"]
    assert 0.35575 < lo <= hi < 0.35576 and table["gain_lower"] > 0.3143
    assert [row[1:] for row in table["rows"]] == [
        ["0.8100", "0.8100", "0.6399"],
        ["0.4542", "1.0941", "0.3558"],
        ["0.8100", "1.4499", "0.0000"],
    ]
    print("Section 6.2 and auxiliary checks passed. Verified 154 cell records and 1,558 exclusions.")


def check_simulation():
    data = json.loads((HERE / "simulation.json").read_text(encoding="utf8"))
    assert len(data["noise_sha256"]) == len(set(data["noise_sha256"])) == 128
    rows = read_csv("simulation.csv")
    index = {(r["group"], r["steps"], r["demand"], r["rule"]): r for r in rows}
    assert len(index) == len(rows) == 52
    for r in rows:
        avg = sum(float(r[f"command_{j}"]) for j in range(8)) / 8
        assert abs(avg - float(r["delivery"])) < 1e-12
    # Values follow the row and column order of the printed tables.
    expected = {
        ("A", "alternating"): (
            [0.572338, 0.750000, 0.750000, 0.192779, 0.160212, 0.160212, 0.667598, 1.140100, 1.140100],
            0,
        ),
        ("A", "delayed"): (
            [0.563034, 0.596135, 0.750000, 0.144926, 0.141810, 0.119303, 0.646773, 0.738960, 1.140100],
            64,
        ),
        ("A", "switching"): (
            [0.427830, 0.453356, 0.485000, 0.300501, 0.295099, 0.288479, 0.376154, 0.443270, 0.524100],
            61,
        ),
        ("B", "alternating"): (
            [0.382213, 0.654237, 0.654274, 0.263626, 0.183244, 0.183239, 0.301242, 0.875793, 0.875902],
            3,
        ),
        ("B", "delayed"): (
            [0.374214, 0.443839, 0.553436, 0.221394, 0.203390, 0.171426, 0.289315, 0.453687, 0.703197],
            62,
        ),
        ("B", "switching"): (
            [0.445758, 0.501878, 0.510103, 0.257005, 0.246707, 0.243312, 0.294779, 0.453004, 0.477645],
            19,
        ),
    }
    for (g, demand), (values, wins) in expected.items():
        row = [
            round(float(index[g, "1024", demand, rule][key]), 6)
            for key in ("delivery", "loss", "energy")
            for rule in ("pointwise", "one_step", "recursive")
        ]
        assert row == values, (g, demand, row)
        assert data["comparisons"][f"{g}_1024_{demand}"]["lower_loss"] == wins
    expected_persistent = {
        ("A", "recursive"): [1.068316, 0.016224, 1.168757, 0.112205],
        ("A", "scheduled"): [0.914100, 0.018056, 0.966999, 0.097888],
        ("B", "recursive"): [0.713153, 0.108923, 0.527279, 0.153594],
        ("B", "scheduled"): [0.578378, 0.112855, 0.430167, 0.149753],
    }
    for (g, rule), values in expected_persistent.items():
        record = index[g, "1024", "persistent", rule]
        assert [
            round(float(record[k]), 6)
            for k in ("delivery", "terminal_squared_error", "energy", "loss")
        ] == values
    # Section 7 uses unrounded means. Recheck at the printed precision as well.
    for precision in (None, 6):
        def mean(group, demand, rule, key):
            x = float(index[group, "1024", demand, rule][key])
            return x if precision is None else round(x, precision)

        def percent(group, demand, baseline, treatment, key):
            x = mean(group, demand, baseline, key)
            y = mean(group, demand, treatment, key)
            return round(100 * (y / x - 1), 2)

        for group, demand, baseline, treatment, key, reported in (
            ("B", "alternating", "pointwise", "recursive", "delivery", 71.18),
            ("B", "alternating", "pointwise", "one_step", "delivery", 71.17),
            ("B", "alternating", "pointwise", "recursive", "loss", -30.49),
            ("B", "delayed", "one_step", "recursive", "delivery", 24.69),
            ("B", "delayed", "one_step", "recursive", "loss", -15.72),
            ("B", "delayed", "one_step", "recursive", "energy", 55.00),
            ("A", "delayed", "one_step", "recursive", "delivery", 25.81),
            ("A", "delayed", "one_step", "recursive", "loss", -15.87),
            ("B", "switching", "one_step", "recursive", "loss", -1.38),
            ("A", "persistent", "recursive", "scheduled", "energy", -17.26),
            ("B", "persistent", "recursive", "scheduled", "energy", -18.42),
            ("A", "persistent", "recursive", "scheduled", "loss", -12.76),
            ("B", "persistent", "recursive", "scheduled", "loss", -2.50),
        ):
            actual = percent(group, demand, baseline, treatment, key)
            assert actual == reported, (group, demand, key, actual, precision)
            if baseline != "pointwise":
                entry = data["comparisons"][f"{group}_1024_{demand}"]["percent_change"]
                assert round(entry[key], 2) == reported

        for key, weight, reported in (
            ("terminal_squared_error", 1.0, 0.00393),
            ("energy", 0.08, -0.00777),
        ):
            change = mean("B", "persistent", "scheduled", key) - mean(
                "B", "persistent", "recursive", key
            )
            assert round(weight * change, 5) == reported
    print("Section 7 passed for both unrounded and six-decimal means.")
    print("Table 1 and supplementary simulation rows passed. Verified 128 input hashes and 52 simulation rows.")


if __name__ == "__main__":
    check_certificate()
    check_simulation()
