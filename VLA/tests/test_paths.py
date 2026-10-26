from pathlib import Path
from feint_pi05 import paths


def test_dataset_root_exists_and_has_samples():
    assert (paths.DATASET_ROOT / "samples" / "val.jsonl.gz").is_file()


def test_roots_are_absolute():
    for p in (paths.DATASET_ROOT, paths.LEROBOT_DATA_ROOT, paths.OUTPUTS_ROOT, paths.PI05_BASE):
        assert isinstance(p, Path) and p.is_absolute()
