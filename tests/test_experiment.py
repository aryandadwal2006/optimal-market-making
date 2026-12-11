import csv
import json

from optimal_market_making.experiment import run_benchmark


def test_benchmark_writes_reproducible_artifacts(tmp_path) -> None:
    summary = run_benchmark(
        runs=2,
        steps=10,
        seed=19,
        output=tmp_path,
    )

    assert set(summary["strategies"]) == {
        "symmetric",
        "avellaneda_stoikov",
        "finite_inventory_hjb",
    }

    summary_path = tmp_path / "summary.json"
    runs_path = tmp_path / "runs.csv"
    assert summary_path.is_file()
    assert runs_path.is_file()

    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    assert stored["configuration"]["seed"] == 19

    with runs_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {row["strategy"] for row in rows} == set(summary["strategies"])
