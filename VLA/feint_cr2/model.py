"""FeintVLA: Cosmos-Reason2 VLM + Alpamayo 1.5 flow-matching expert, with the two-stage training forward."""
from __future__ import annotations

import einops
import torch
from alpamayo1_5.config import Alpamayo1_5Config
from alpamayo1_5.diffusion.flow_matching import FlowMatching
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

from .action_space import N_STEPS
from .paths import BACKBONE

PIXELS = 256 * 256


class FeintFlowMatching(FlowMatching):
    """The inference-only FlowMatching of alpamayo1_5 plus the training side (the recipe's two methods).

    Sampling integrates x from noise at t = 0 to data at t = 1 with x += dt * v, so the training path is
    x_t = (1 - t) * noise + t * action and the target vector field is action - noise. t ~ Beta(1.5, 1) * 0.999
    (the beta schedule of pi0 / Alpamayo-R1)."""

    def __init__(self, *args, beta_alpha: float = 1.5, beta_beta: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta_alpha, self.beta_beta = beta_alpha, beta_beta

    def construct_training_data(self, action):
        b = action.shape[0]
        noise = torch.randn_like(action)
        t = torch.distributions.Beta(self.beta_alpha, self.beta_beta).sample((b,)).to(action) * 0.999
        t = t.view(b, *[1] * (action.dim() - 1))
        return {"x": action, "noise": noise, "timesteps": t, "noisy_x": (1 - t) * noise + t * action}

    def compute_loss_from_pred(self, training_data, pred):
        target = training_data["x"] - training_data["noise"]
        return torch.nn.functional.mse_loss(pred.float(), target.float())


def make_config(backbone=BACKBONE, attn="flash_attention_2", expert_hidden=1024, expert_intermediate=2816):
    return Alpamayo1_5Config(
        vlm_name_or_path=str(backbone), vlm_backend="qwenvl3", traj_vocab_size=256,
        tokens_per_history_traj=0, tokens_per_future_traj=2 * N_STEPS,
        min_pixels=PIXELS, max_pixels=PIXELS, add_special_tokens=True,
        traj_tokenizer_cfg=None, hist_traj_tokenizer_cfg=None,
        model_dtype="bfloat16", attn_implementation=attn,
        action_space_cfg={"_target_": "feint_cr2.action_space.FeintVelocityActionSpace"},
        diffusion_cfg={"_target_": "feint_cr2.model.FeintFlowMatching", "int_method": "euler", "x_dims": None},
        action_in_proj_cfg={"_target_": "alpamayo1_5.models.action_in_proj.PerWaypointActionInProjV2",
                            "hidden_size": 512, "max_freq": 100.0, "num_enc_layers": 2, "num_fourier_feats": 20},
        action_out_proj_cfg={"_target_": "torch.nn.Linear"},
        expert_cfg={"hidden_size": expert_hidden, "intermediate_size": expert_intermediate},
        keep_same_dtype=True, expert_non_causal_attention=True,
    )


class FeintVLA(Alpamayo1_5):
    def fuse_traj_tokens(self, input_ids, traj_data=None):
        return input_ids                       # no history tokens; future tokens are literal <i..> in the text

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw, labels=None, action_chunk=None,
                stage=1, stop_grad_from_vlm=True, **_):
        vlm_kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
                          image_grid_thw=image_grid_thw, use_cache=stage == 2)
        if stage == 1:
            out = self.vlm(labels=labels, **vlm_kwargs)
            return {"loss": out.loss, "vlm_loss": out.loss, "flow_loss": None, "logits": out.logits}
        with torch.no_grad():
            vlm_out = self.vlm(**vlm_kwargs)
        start_id = self.config.traj_token_ids["future_start"]
        last_start = (input_ids == start_id).nonzero(as_tuple=False)[-1, 1] + 1
        action = action_chunk.to(self.expert.dtype).reshape(-1, *self.action_space.get_action_space_dims())
        td = self.diffusion.construct_training_data(action)
        embeds = self.action_in_proj(td["noisy_x"], td["timesteps"])
        kv = vlm_out.past_key_values
        kv.crop(int(last_start))
        if stop_grad_from_vlm:
            for layer in kv.layers:
                layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
        n = embeds.shape[1]
        pos = einops.repeat(torch.arange(n, device=embeds.device), "l -> 3 b l", b=input_ids.shape[0]).clone()
        pos += (vlm_out.rope_deltas + kv.get_seq_length()).to(pos.device)
        kw = {"is_causal": False} if self.config.expert_non_causal_attention else {}
        ex = self.expert(inputs_embeds=embeds, position_ids=pos, past_key_values=kv, attention_mask=None,
                         use_cache=True, **kw)
        pred = self.action_out_proj(ex.last_hidden_state[:, -n:]).view(-1, *self.action_space.get_action_space_dims())
        loss = self.diffusion.compute_loss_from_pred(training_data=td, pred=pred)
        return {"loss": loss, "vlm_loss": None, "flow_loss": loss, "logits": None}


def set_trainable(model, stage):
    for p in model.vlm.parameters():
        p.requires_grad = stage == 1
    for mod in (model.expert, model.action_in_proj, model.action_out_proj):
        for p in mod.parameters():
            p.requires_grad = stage == 2


def load_model(backbone_or_checkpoint, attn="flash_attention_2", device="cuda"):
    path = str(backbone_or_checkpoint)
    if path.startswith("nvidia/") or path.rstrip("/").endswith("Cosmos-Reason2-2B"):
        model = FeintVLA.from_pretrained_submodules(make_config(path, attn=attn))
    else:
        model = FeintVLA.from_pretrained(path, attn_implementation=attn)
    return model.to(device)
