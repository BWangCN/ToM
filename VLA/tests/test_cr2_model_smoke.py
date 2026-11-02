import pytest, torch
from feint_cr2 import data, model as M, paths

pytestmark = pytest.mark.skipif(not (str(paths.BACKBONE).startswith("/") and torch.cuda.is_available()),
                                reason="needs backbone + GPU")


@pytest.fixture(scope="module")
def batch_and_model():
    processor, tok = data.load_processor()
    from feint_pi05.convert import iter_episodes
    _, samples = next(iter_episodes("val"))
    exs = [data.add_pixels(data.encode_example(processor, tok, s, paths.DATASET_ROOT), processor) for s in samples[:2]]
    batch = {k: v.cuda() for k, v in data.collate(exs, tok.pad_token_id).items()}
    m = M.load_model(paths.BACKBONE, attn="sdpa", device="cuda")
    assert len(tok) == m.config.vocab_size
    return batch, m


def test_stage1_loss_finite_and_only_vlm_has_grad(batch_and_model):
    batch, m = batch_and_model
    M.set_trainable(m, 1); m.zero_grad()
    out = m(**batch, stage=1)
    assert torch.isfinite(out["loss"]) and out["flow_loss"] is None
    out["loss"].backward()
    assert any(p.grad is not None for p in m.vlm.parameters())
    assert all(p.grad is None for p in m.expert.parameters())


def test_stage2_loss_finite_and_vlm_frozen(batch_and_model):
    batch, m = batch_and_model
    M.set_trainable(m, 2); m.zero_grad()
    out = m(**batch, stage=2)
    assert torch.isfinite(out["loss"]) and out["vlm_loss"] is None
    out["loss"].backward()
    assert all(p.grad is None for p in m.vlm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.expert.parameters())
