"""Are the gradients of fla's fast delta-rule kernels right on this card?

9 Dec 2026. On Hopper cards (H100, H200) fla 0.6.0 sends one backward kernel (chunk_bwd_dqkwg) to
TileLang, its work-around for wrong gradients of the Triton version there (fla issue 640). TileLang
cannot compile on these nodes (nvcc 12.0), so a job here runs with FLA_TILELANG=0 and the backward
pass uses the Triton kernels that the work-around avoids. This file measures whether those kernels
give the gradients of fla's own plain-torch reference (naive_recurrent_gated_delta_rule, run through
autograd) on this card: several shapes (among them those that fail in issue 640: about 4% error in
the gradients of beta, g and k with half-precision inputs), fp32, bf16 and fp16 inputs, with and
without the kernel's own normalisation of q and k. The reference is computed in fp32 from the same
(rounded) inputs. It decides nothing by itself; it prints the numbers and exits 0 when every gradient is
within TOLERANCE of the reference (relative, in the 2-norm), 3 when one is not, 4 when it could not run.
"""
import os
import sys
import traceback

TOLERANCE = 1e-2
SHAPES = [(4, 1024, 4, 128), (2, 1500, 4, 128), (4, 2048, 8, 64), (3, 1024, 4, 100), (1, 777, 2, 128), (1, 64, 1, 32)]


def one_case(torch, shape, in_kernel_norm, seed, dtype):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    torch.manual_seed(seed)
    batch, length, heads, dim = shape
    raw = {
        "q": torch.randn(batch, length, heads, dim, device="cuda"),
        "k": torch.randn(batch, length, heads, dim, device="cuda"),
        "v": torch.randn(batch, length, heads, dim, device="cuda"),
        "g": -torch.rand(batch, length, heads, device="cuda"),
        "beta": torch.rand(batch, length, heads, device="cuda"),
    }
    # Values a half-precision tensor can hold, kept in fp32 leaves: both paths start from the same numbers.
    raw = {key: value.to(dtype).float() for key, value in raw.items()}
    weight = torch.randn(batch, length, heads, dim, device="cuda")
    grads = {}
    outs = {}
    for name in ("fast", "ref"):
        leaf = {key: value.clone().requires_grad_() for key, value in raw.items()}
        if name == "fast":
            q, k = leaf["q"].to(dtype), leaf["k"].to(dtype)
            if not in_kernel_norm:
                q = torch.nn.functional.normalize(q, dim=-1)
                k = torch.nn.functional.normalize(k, dim=-1)
            out = chunk_gated_delta_rule(q, k, leaf["v"].to(dtype), leaf["g"].to(dtype), leaf["beta"].to(dtype),
                                         use_qk_l2norm_in_kernel=in_kernel_norm)[0]
        else:
            q = torch.nn.functional.normalize(leaf["q"], dim=-1)
            k = torch.nn.functional.normalize(leaf["k"], dim=-1)
            out = naive_recurrent_gated_delta_rule(q, k, leaf["v"], leaf["beta"], leaf["g"])[0]
        loss = (out.float() * weight).sum() / out.numel()
        loss.backward()
        torch.cuda.synchronize()
        grads[name] = {key: value.grad.detach().double() for key, value in leaf.items()}
        outs[name] = out.detach().double()
    forward = float((outs["fast"] - outs["ref"]).norm() / outs["ref"].norm())
    worst = 0.0
    parts = []
    for key in raw:
        ref = grads["ref"][key]
        diff = float((grads["fast"][key] - ref).norm() / ref.norm().clamp_min(1e-30))
        worst = max(worst, diff)
        parts.append(f"{key} {diff:.2e}")
    print(f"gradient check: {str(dtype)[6:]:8s} shape {shape}, norm in kernel {in_kernel_norm}: forward {forward:.2e}; gradients " + ", ".join(parts), flush=True)
    return worst


def main() -> int:
    try:
        import torch
        import fla
        import triton
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 4
    if not torch.cuda.is_available():
        print("gradient check: no GPU here")
        return 4
    print(f"gradient check: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}, torch {torch.__version__}, "
          f"triton {triton.__version__}, fla {getattr(fla, '__version__', '?')}, FLA_TILELANG={os.environ.get('FLA_TILELANG')}", flush=True)
    worst = 0.0
    try:
        seed = 0
        # PCB_GRAD_DTYPES picks the input types (a lane's own check uses bfloat16, the model's). float16 says
        # nothing here: the loss divides by the element count, so its incoming gradient is below fp16's range.
        names = [n for n in os.environ.get("PCB_GRAD_DTYPES", "float32,bfloat16,float16").split(",") if n]
        for dtype in (getattr(torch, n) for n in names):
            for shape in SHAPES:
                for in_kernel_norm in (True, False):
                    seed += 1
                    worst = max(worst, one_case(torch, shape, in_kernel_norm, seed, dtype))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 4
    verdict = "WITHIN" if worst < TOLERANCE else "OUTSIDE"
    print(f"gradient check: worst relative gradient difference {worst:.2e}: {verdict} the tolerance {TOLERANCE:.0e}", flush=True)
    return 0 if worst < TOLERANCE else 3


if __name__ == "__main__":
    sys.exit(main())
