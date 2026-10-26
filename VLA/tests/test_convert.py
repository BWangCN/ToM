import gzip, json
import numpy as np
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from feint_pi05 import convert, paths


def _first_episodes(split, n):
    out, seen = {}, []
    with gzip.open(paths.DATASET_ROOT / "samples" / f"{split}.jsonl.gz", "rt") as f:
        for line in f:
            s = json.loads(line)
            if s["episode_id"] not in out:
                if len(seen) == n:
                    break
                seen.append(s["episode_id"]); out[s["episode_id"]] = []
            out[s["episode_id"]].append(s)
    return out


def test_convert_three_val_episodes(tmp_path):
    eps = _first_episodes("val", 3)
    res = convert.convert("val", "all", "test/val3", tmp_path, max_episodes=3)
    ds = LeRobotDataset("test/val3", root=tmp_path / "test/val3")
    assert res["episodes"] == 3 and ds.meta.total_episodes == 3
    assert res["steps"] == sum(len(v) for v in eps.values()) == len(ds)
    assert ds.fps == 10
    first = next(iter(eps.values()))
    item = ds[0]
    np.testing.assert_allclose(item["action"].numpy(), first[0]["action"], atol=1e-4)
    np.testing.assert_allclose(item["observation.state"].numpy(), first[0]["state"], atol=1e-4)
    assert item["task"] == first[0]["instruction"]
    img = item["observation.images.top"]            # [3, 256, 256] float in [0, 1]
    assert tuple(img.shape) == (3, 256, 256)
    rgb = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    blue = ((rgb[..., 2] > 150) & (rgb[..., 0] < 100)).sum()
    orange = ((rgb[..., 0] > 180) & (rgb[..., 2] < 100)).sum()
    assert blue > 20 and orange > 20                 # both robots survive video encoding
    meta = [json.loads(l) for l in open(tmp_path / "test/val3/episodes_meta.jsonl")]
    assert len(meta) == 3 and meta[0]["episode_id"] == list(eps)[0] and "outcome" in meta[0]


def test_filter_credited_keeps_only_credited(tmp_path):
    res = convert.convert("val", "credited", "test/val_cred", tmp_path, max_episodes=2)
    meta = [json.loads(l) for l in open(tmp_path / "test/val_cred/episodes_meta.jsonl")]
    assert res["episodes"] == 2 and all(m["credit"] for m in meta)


def test_refuses_overwrite(tmp_path):
    convert.convert("val", "all", "test/v", tmp_path, max_episodes=1)
    with pytest.raises(FileExistsError):
        convert.convert("val", "all", "test/v", tmp_path, max_episodes=1)
