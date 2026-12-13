"""Quick check that this card computes correctly and runs the delta-rule GPU kernels of `fla`.

9 Dec 2026: every H100 attempt of this project had landed on node xgpi0 (hang on 3 Dec, "illegal
instruction" and "illegal memory access" on 9 Dec). A diagnosis there (job 1291385) showed that
plain float64 matrix products on that card differ from the CPU's by factors of order one: the
node is unsound, whatever the kernels. This file checks a card in about a minute before a 3-hour
job relies on it: (1) matrix products against the CPU, (2) fla's chunked gated delta rule, forward
and backward, with fp32 and with bf16 inputs (the model feeds bf16). It does not start vLLM.

Exit 0: all ran and agreed. Exit 3: wrong numbers or an error inside the GPU calls (the card or
node cannot be used). Exit 4: the check itself could not run (no GPU, import problem, out of
memory, card busy); the caller goes on and the real steps decide.
"""
import os
import sys
import traceback

NOT_THE_CARD = ("out of memory", "busy or unavailable", "driver version", "no kernel image")


def matmul_agrees(torch) -> bool:
    torch.manual_seed(0)
    worst = 0.0
    for i in range(24):
        n = 256 + 64 * (i % 9)
        a = torch.randn(n, n, dtype=torch.float64)
        b = torch.randn(n, n, dtype=torch.float64)
        ref = a @ b
        got = (a.cuda() @ b.cuda()).cpu()
        worst = max(worst, float((ref - got).abs().max() / ref.abs().max()))
    print(f"card check: float64 matrix products, worst relative difference to the CPU {worst:.3e}", flush=True)
    return worst < 1e-9


def fla_runs(torch) -> bool:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    torch.manual_seed(0)
    batch, length, heads, key_dim, value_dim = 1, 1024, 4, 128, 128
    for dtype in (torch.float32, torch.bfloat16):
        q = torch.randn(batch, length, heads, key_dim, device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn(batch, length, heads, key_dim, device="cuda", dtype=dtype, requires_grad=True)
        v = torch.randn(batch, length, heads, value_dim, device="cuda", dtype=dtype, requires_grad=True)
        g = (-torch.rand(batch, length, heads, device="cuda")).requires_grad_()
        beta = torch.rand(batch, length, heads, device="cuda", dtype=dtype).requires_grad_()
        out = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        out = out[0] if isinstance(out, (tuple, list)) else out
        loss = out.float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize()
        grads = [t.grad for t in (q, k, v, g, beta)]
        finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(x).all()) for x in grads if x is not None)
        print(f"card check: fla kernels with {dtype} inputs: loss {float(loss):.6f}, finite {finite}", flush=True)
        if not finite:
            return False
    return True


def print_reference_difference(torch) -> None:
    """Information only: fla's fast kernels against its own plain-torch reference on this card."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
        torch.manual_seed(1)
        shape = (1, 512, 2, 64)
        q = torch.nn.functional.normalize(torch.randn(*shape, device="cuda"), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(*shape, device="cuda"), dim=-1)
        v = torch.randn(*shape, device="cuda")
        g = -torch.rand(*shape[:3], device="cuda")
        beta = torch.rand(*shape[:3], device="cuda")
        with torch.no_grad():
            fast = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=False)[0]
            ref = naive_recurrent_gated_delta_rule(q, k, v, beta, g)[0]
        diff = float((fast - ref).abs().max() / ref.abs().max())
        print(f"card check (information): fast kernels against the plain reference, relative difference {diff:.3e}", flush=True)
    except Exception as error:  # noqa: BLE001 - this comparison never decides
        print(f"card check (information): reference comparison did not run: {type(error).__name__}: {str(error)[:200]}", flush=True)


def main() -> int:
    try:
        import torch
        import fla  # noqa: F401 - an import problem makes the check inconclusive, not failed
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 4
    if not torch.cuda.is_available():
        print("card check: no GPU here")
        return 4
    print(f"card check: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}, "
          f"torch {torch.__version__}, TRITON_OVERRIDE_ARCH={os.environ.get('TRITON_OVERRIDE_ARCH')}, "
          f"FLA_TILELANG={os.environ.get('FLA_TILELANG')}, TRITON_CACHE_DIR={os.environ.get('TRITON_CACHE_DIR')}", flush=True)
    try:
        if not matmul_agrees(torch):
            print("card check: WRONG MATRIX PRODUCTS on this card", flush=True)
            return 3
        if not fla_runs(torch):
            print("card check: NON-FINITE NUMBERS from fla's kernels", flush=True)
            return 3
    except (TypeError, ValueError, AttributeError, ImportError):
        traceback.print_exc()
        return 4
    except Exception as error:  # noqa: BLE001 - any error inside the GPU calls counts against the card
        traceback.print_exc()
        if any(text in str(error) for text in NOT_THE_CARD):
            return 4
        return 3
    print_reference_difference(torch)
    print("card check: OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
