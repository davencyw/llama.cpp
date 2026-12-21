from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf, logger
from .pockettts import PocketTTSMmprojModel, PocketTTSModel, _load_safetensors

# Phonon (Gradium) is built on pocket-tts, the pocket-tts code paths are reused.
# Differences with pocket-tts:
# - the checkpoint has a config.json, and the conditioners have longer tensor names
# - a constant condition (num_speakers + duration_delta) is added to every audio latent row (audio BOS and generated latents)
#   it is folded into the <|audio_bos|> row, and into a bias of input_linear for the generated latents
# - there is no voice encoder, a voice is a precomputed speaker_wavs, projected by speaker_wavs.output_proj
# - the time embedding of the flow net ends with a real RMSNorm, not the variance one of pocket-tts
# - the end-of-speech threshold is different

_ARCH = "GradiumPhononTTSForConditionalGeneration"
_COND = "flow_lm.condition_provider.conditioners."


def _read_config(dir_model: Path) -> dict[str, Any] | None:
    path = dir_model / "config.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        return None
    if _ARCH in (config.get("architectures") or []):
        return config
    if all(key in config for key in ("flow_lm", "mimi", "fuser", "conditioners")):
        return _transformers_fields(config)
    return None


def _transformers_fields(config: dict[str, Any]) -> dict[str, Any]:
    # some checkpoints (phonon-4.5m-en-9voices) only have the reference's own config, derive the fields read here from it
    flow = config["flow_lm"]
    if any(key in flow for key in ("attn_dim", "num_kv_heads", "z_dim")):
        raise NotImplementedError("unsupported flow_lm config")
    duration = next(c["continuous"] for c in config["conditioners"] if c["name"] == "duration_delta")
    return {
        **config,
        "architectures": [_ARCH],
        "hidden_size": flow["d_model"],
        "num_hidden_layers": flow["num_layers"],
        "num_attention_heads": flow["num_heads"],
        "num_key_value_heads": flow["num_heads"],
        "head_dim": flow["d_model"] // flow["num_heads"],
        "intermediate_size": flow["dim_feedforward"],
        "rope_theta": flow["max_period"],
        "rope_parameters": {"rope_theta": flow["max_period"], "rope_type": "default"},
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 8192,
        "vocab_size": flow["n_bins"] + 1,
        "latent_dim": flow["ldim"],
        "num_speakers": 1,
        "duration_delta": 0.0,
        "duration_delta_embedding_dim": duration["dim"],
        "duration_delta_scale": duration["scale_factor"],
        "duration_delta_max_period": duration["max_period"],
        "flow_head_config": {
            "flow_type": flow.get("flow_type", "lsd"),
            "hidden_size": flow["flow_dim"],
            "num_hidden_layers": flow["flow_depth"],
            "latent_dim": flow["ldim"],
            "condition_dim": flow["d_model"],
        },
    }


def _table_voices(config: dict[str, Any]) -> list[str]:
    # a checkpoint without a voice prompt speaks the values of its voice_name table, the default one first
    if "speaker_wavs" in config["fuser"]["prepend"]:
        return []
    lut = next((c["lut"] for c in config["conditioners"] if c["name"] == "voice_name"), None)
    if lut is None:
        return []
    values = list(lut["possible_values"])
    if lut.get("default_value") in values:
        values.remove(lut["default_value"])
        values.insert(0, lut["default_value"])
    return values


@ModelBase.register_hparams_loader(lambda dir_model: _read_config(dir_model) is not None)
def _load_hparams(dir_model: Path) -> dict[str, Any]:
    config = _read_config(dir_model)
    assert config is not None
    logger.info("gguf: detected a phonon checkpoint")

    # mtmd hardcodes the mimi decoder of pocket-tts
    mimi = config["mimi"]
    if mimi["ratios"] != [6, 5, 4] or mimi["transformer_context"] != 250 or mimi["frame_rate"] != 12.5:
        raise NotImplementedError("unsupported mimi decoder")
    if config["flow_head_config"].get("flow_type", "lsd") not in ("lsd", "drifting"):
        raise NotImplementedError(f"unsupported flow head {config['flow_head_config']['flow_type']!r}")

    return {
        **config,
        # extra row for <|audio_bos|>, see PocketTTSModel._embd_table()
        "vocab_size": config["vocab_size"] + 1,
        "audio_config": {
            "num_hidden_layers": mimi["transformer_num_layers"],
            "hidden_size": mimi["transformer_d_model"],
            "intermediate_size": mimi["transformer_dim_feedforward"],
            "num_attention_heads": mimi["transformer_num_heads"],
        },
    }


def _condition(tensors: dict[str, Callable[[], Tensor]], config: dict[str, Any]) -> Tensor:
    # sum of the conditions, see get_condition_embeds() in the reference
    def w(name: str) -> Tensor:
        return tensors[_COND + name]().float()

    cond = w("num_speakers.embed.weight")[config["num_speakers"]] @ w("num_speakers.output_proj.weight").T
    half = config["duration_delta_embedding_dim"] // 2
    exponents = torch.arange(half, dtype=torch.float32) / (half - 1)
    phases = config["duration_delta_scale"] * config["duration_delta"] / config["duration_delta_max_period"] ** exponents
    return cond + torch.cat([phases.cos(), phases.sin()]) @ w("duration_delta.output_proj.weight").T


class _PhononTensors(ModelBase):
    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("flow_lm.flow.w_s_t.") or name.endswith(".learnt_padding"):
            return None # training only
        if name == _COND + "transcript_in_segment.embed.weight":
            name = "flow_lm.conditioner.embed.weight"
        return super().filter_tensors((name, gen))


@ModelBase.register(_ARCH)
@ModelBase.example("gradium/phonon-31m-en")
class PhononTTSModel(_PhononTensors, PocketTTSModel):
    model_arch = gguf.MODEL_ARCH.POCKETTTS

    def _embd_table(self, embed: Tensor) -> Tensor:
        proj = self.model_tensors.get(_COND + "transcript_in_segment.output_proj.weight")
        if proj is not None:
            # a narrow text table is projected to the model width, it is folded here
            embed = (embed.float() @ proj().float().T).to(embed.dtype)
        table = super()._embd_table(embed)
        # the last row is <|audio_bos|>, it gets the condition like the generated latents
        cond = _condition(self.model_tensors, self.hparams).to(table.dtype)
        return torch.cat([table[:-1], table[-1:] + cond], dim=0)


@ModelBase.register(_ARCH)
@ModelBase.example("gradium/phonon-31m-en")
class PhononTTSMmprojModel(_PhononTensors, PocketTTSMmprojModel):
    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_gen_audio_eos_threshold(self.global_config["eos_threshold"])
        self.gguf_writer.add_gen_audio_flow_time_rms_norm(self.global_config["flow_lm"].get("time_rms_norm") == "rms")
        self.gguf_writer.add_gen_audio_flow_drifting(self.global_config["flow_head_config"].get("flow_type", "lsd") == "drifting")
        voices = _table_voices(self.global_config)
        self.gguf_writer.add_gen_audio_default_voice(voices[0] if voices else "default")

    def gen_model_variant(self) -> str:
        return "phonon"

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # voice conditions are read on the host
        if new_name.startswith("voice_cond."):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        voices = _table_voices(self.global_config)
        if voices:
            # a table voice has no prompt, its row of the voice_name table is added like the other conditions
            embed = self.model_tensors[_COND + "voice_name.embed.weight"]().float()
            proj = self.model_tensors[_COND + "voice_name.output_proj.weight"]().float()
            values = next(c["lut"] for c in self.global_config["conditioners"] if c["name"] == "voice_name")["possible_values"]
            for name in voices:
                yield (f"voice_cond.{name}", embed[values.index(name)] @ proj.T)
            return
        # a voice is speaker_wavs [1, n_embd_spk, n_frames], the backbone takes it through speaker_wavs.output_proj
        paths = {"default": self.dir_model / "default-voice.safetensors"}
        paths.update({path.stem: path for path in sorted((self.dir_model / "voices").glob("*.safetensors"))})
        paths = {name: path for name, path in paths.items() if path.is_file()}
        if not paths:
            return
        proj_name = _COND + "speaker_wavs.output_proj.weight"
        proj = _load_safetensors(self.dir_model / "model.safetensors", (proj_name,))[proj_name].float()
        for name, path in paths.items():
            wavs = _load_safetensors(path, ("speaker_wavs",))["speaker_wavs"].float()
            logger.info(f"voice {name}: {wavs.shape[-1]} frames")
            yield (f"voice.{name}", wavs[0].T @ proj.T)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.startswith("voice_cond."):
            yield (name, data_torch)
            return
        if name == "flow_lm.input_linear.weight":
            cond = _condition(self.model_tensors, self.global_config)
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_GEN_INPUT_LINEAR, suffix=".bias"), cond)
        if name == "mimi.decoder_transformer.input_proj.weight":
            # the small mimi: its transformer is narrower than the decoder dim
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_GEN_WAV_TFM_IN_PROJ), data_torch)
            return
        yield from super().modify_tensors(data_torch, name, bid)
