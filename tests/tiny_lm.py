"""Small offline stand-ins for the Qwen tokenizer and model.

``CharTokenizer`` is pure Python: one id per character, the Qwen special
tokens as single ids, and a chat template that renders like the Qwen3.5
template with thinking off. ``hf_char_tokenizer`` builds the same tokenizer as
a transformers fast tokenizer, and ``tiny_qwen35`` a randomly initialised
Qwen3.5 text model with the real layer layout (3 gated delta rule layers to 1
attention layer). Both need torch and transformers.
"""

from __future__ import annotations

import string
import sys
from typing import Any

GPU_KERNEL_PACKAGES = ("fla", "causal_conv1d")


def _block_gpu_kernels_without_cuda() -> None:
    """On a CPU node with flash-linear-attention installed, transformers would bind its
    Triton kernels and the tiny model would fail; a None entry makes the import fail, so
    the torch fallback is bound. Runs before any Qwen3.5 modeling module is imported."""
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        for name in GPU_KERNEL_PACKAGES:
            sys.modules.setdefault(name, None)


_block_gpu_kernels_without_cuda()

SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
CHARS = tuple(string.printable)
VOCAB = {token: i for i, token in enumerate((*SPECIALS, *CHARS))}
PAD_ID, EOT_ID = VOCAB["<|endoftext|>"], VOCAB["<|im_end|>"]
EMPTY_THINK = "<think>\n\n</think>\n\n"

CHAT_TEMPLATE = (
    "{%- for m in messages -%}"
    "{{ '<|im_start|>' + m['role'] + '\\n' }}"
    "{%- if m['role'] == 'assistant' -%}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif -%}"
    "{{ m['content'] + '<|im_end|>\\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and not enable_thinking -%}"
    "{{ '<think>\\n\\n</think>\\n\\n' }}{%- else -%}{{ '<think>\\n' }}{%- endif -%}"
    "{%- endif -%}"
)


def render(messages: list[dict[str, str]], add_generation_prompt: bool,
           enable_thinking: bool = True) -> str:
    out = []
    for m in messages:
        think = EMPTY_THINK if m["role"] == "assistant" else ""
        out.append(f"<|im_start|>{m['role']}\n{think}{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        think = EMPTY_THINK if not enable_thinking else "<think>\n"
        out.append("<|im_start|>assistant\n" + think)
    return "".join(out)


class CharTokenizer:
    """The pure-Python tokenizer: specials first, then one id per character."""

    unk_token_id = None

    def __init__(self, think_in_prompt: bool = True, trims_answer: bool = False) -> None:
        self.think_in_prompt = think_in_prompt
        self.trims_answer = trims_answer
        self._inverse = {i: t for t, i in VOCAB.items()}

    def encode(self, text: str) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            special = next((s for s in SPECIALS if text.startswith(s, i)), None)
            if special:
                ids.append(VOCAB[special])
                i += len(special)
            else:
                ids.append(VOCAB[text[i]])
                i += 1
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text)}

    def decode(self, ids: list[int]) -> str:
        return "".join(self._inverse[i] for i in ids)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return VOCAB.get(token)

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = True,
                            add_generation_prompt: bool = False,
                            enable_thinking: bool = True) -> Any:
        if self.trims_answer:
            messages = [{**m, "content": m["content"][:-1]} if m["role"] == "assistant" else m
                        for m in messages]
        text = render(messages, add_generation_prompt, enable_thinking)
        if not self.think_in_prompt and add_generation_prompt:
            text = text[:-len(EMPTY_THINK)]
        return {"input_ids": self.encode(text)} if tokenize else text


def hf_char_tokenizer() -> Any:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel(vocab=dict(VOCAB), unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    backend.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>", chat_template=CHAT_TEMPLATE,
                                  additional_special_tokens=list(SPECIALS[1:]))
    tok.padding_side = "right"
    return tok


def tiny_text_config(vocab_size: int = 128) -> Any:
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_conv_kernel_dim=4,
        eos_token_id=EOT_ID, pad_token_id=PAD_ID, bos_token_id=None, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                         "mrope_interleaved": True},
    )


def tiny_qwen35(seed: int = 0) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(tiny_text_config(), dtype=torch.float32)
    return _widen_head(model)


def _widen_head(model: Any) -> Any:
    """The output head follows a norm, so with the default 0.02 init no logit can pass
    about 0.6 and the loss cannot fall far below log(vocab). A unit init lifts that cap."""
    import torch

    with torch.no_grad():
        model.lm_head.weight.normal_(0.0, 1.0)
    return model


def save_tiny_multimodal(folder: Any, seed: int = 0) -> Any:
    """A sharded Qwen3.5 multimodal checkpoint (tiny vision tower) with the char tokenizer."""
    import torch
    from transformers import AutoModelForImageTextToText, Qwen3_5Config

    config = Qwen3_5Config(
        text_config=tiny_text_config().to_dict(),
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                       "out_hidden_size": 32, "num_position_embeddings": 16},
        image_token_id=120, video_token_id=121, vision_start_token_id=122,
        vision_end_token_id=123, tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = _widen_head(AutoModelForImageTextToText.from_config(config, dtype=torch.float32))
    model.save_pretrained(str(folder), max_shard_size="100KB")
    hf_char_tokenizer().save_pretrained(str(folder))
    return folder
