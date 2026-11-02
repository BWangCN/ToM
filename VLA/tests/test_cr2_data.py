import json, pytest, torch
from feint_cr2 import data, paths
from feint_cr2.action_space import dequantize
from alpamayo1_5.models.base_model import SPECIAL_TOKENS

pytestmark = pytest.mark.skipif(not str(paths.BACKBONE).startswith("/"), reason="backbone not downloaded")


@pytest.fixture(scope="module")
def proc():
    return data.load_processor()


def test_vocab_extended(proc):
    processor, tok = proc
    assert tok.convert_tokens_to_ids("<i255>") - tok.convert_tokens_to_ids("<i0>") == 255
    assert tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_start"]) != tok.unk_token_id


def test_encode_example_masks_and_tokens(proc):
    processor, tok = proc
    from feint_pi05.convert import iter_episodes
    ep_id, samples = next(iter_episodes("val"))
    exs = [data.add_pixels(data.encode_example(processor, tok, s, paths.DATASET_ROOT), processor) for s in samples[:3]]
    n_img = [(e["input_ids"] == tok.convert_tokens_to_ids("<|image_pad|>")).sum().item() for e in exs]
    assert len(set(n_img)) == 1 and n_img[0] > 0                 # constant vision token count
    e = exs[0]
    sup = e["labels"] != -100
    first = int(sup.nonzero()[0])
    assert sup.sum() > 0 and not sup[:first].any()                 # only the tail (assistant turn) is supervised
    ids = e["input_ids"].tolist()
    start = tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_start"])
    end = tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_end"])
    i, j = ids.index(start), ids.index(end)
    assert j - i - 1 == 16
    i0 = tok.convert_tokens_to_ids("<i0>")
    chunk = dequantize([k - i0 for k in ids[i + 1:j]])
    assert abs(chunk - e["action_chunk"].numpy()).max() <= 1 / 255 + 1e-6
    assert e["labels"][i] == start                                    # markers are supervised too
    assert "tom" in e["meta"] and "oracle" in e["meta"]
    decoded = tok.decode(ids[first:], skip_special_tokens=False)
    assert decoded.startswith(SPECIAL_TOKENS["cot_start"] + "Decision:")


def test_cache_roundtrip_and_collate(tmp_path, proc):
    processor, tok = proc
    info = data.build_cache("val", "all", tmp_path / "c", max_episodes=2, processor_and_tokenizer=proc)
    ds = data.CachedDataset(tmp_path / "c", processor)
    assert info["steps"] == len(ds) and json.load(open(tmp_path / "c/index.json"))["steps"] == len(ds)
    assert "pixel_values" not in ds.items[0] and "pixel_values" in ds[0]
    b = data.collate([ds[0], ds[1]], pad_id=tok.pad_token_id)
    assert b["input_ids"].shape[0] == 2 and b["attention_mask"].shape == b["input_ids"].shape
    assert b["action_chunk"].shape == (2, 8, 2) and b["labels"].shape == b["input_ids"].shape
    assert b["pixel_values"].shape[0] == 2 * ds[0]["pixel_values"].shape[0]
