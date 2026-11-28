import subprocess
import sys
from pathlib import Path
from shutil import copyfile


def test_predictive_figures_rebuild_from_published_aggregates(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "docs"
    assets = tmp_path / "docs" / "assets"
    experiments = assets.parent / "experiments"
    assets.mkdir(parents=True)
    experiments.mkdir()
    for name in ("build_figures.py", "development-aggregates.json"):
        copyfile(source / "assets" / name, assets / name)
    report = "phase5-final-evaluation.md"
    copyfile(source / "experiments" / report, experiments / report)

    output = tmp_path / "figures"
    command = [
        sys.executable,
        str(assets / "build_figures.py"),
        "--output-dir",
        str(output),
    ]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)

    assert {path.name for path in output.iterdir()} == {
        "tier-ablation.png",
        "development-step-ap.png",
        "test-step-ap.png",
        "queue-vs-random.png",
        "cutoff-ties.png",
    }
    for path in output.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
