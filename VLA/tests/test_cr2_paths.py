from pathlib import Path
from feint_cr2 import paths


def test_dataset_root_has_samples():
    assert (paths.DATASET_ROOT / "samples" / "val.jsonl.gz").is_file()


def test_roots_absolute_and_backbone_named():
    for p in (paths.DATASET_ROOT, paths.CACHE_ROOT, paths.OUTPUTS_ROOT):
        assert isinstance(p, Path) and p.is_absolute()
    assert "Cosmos-Reason2-2B" in str(paths.BACKBONE)
