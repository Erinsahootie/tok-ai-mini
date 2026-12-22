"""Post-hoc quantization eval (Erin 2026-12-22, Medium quantize+distill).

No retraining: round cycle-6 weights to int8/int4/int2/1-bit,
per-tensor vs per-output-channel, dequantize, measure held-out bpc
delta vs float32 on the cycle-6 stripped held-outs (each stream
capped at CAP tokens so all variants see identical windows; delta
is the point, absolute differs from receipt full-stream numbers).
Only 2-D matrices are quantized; biases/norm gains stay float32
(standard practice, counted in size). Symmetric scales:
qmax = 2^(bits-1)-1; 1-bit = sign * mean|w| per channel/tensor.
Inference compute stays float32 after dequant-on-load, so speed is
measured to show there is no gain without int kernels in the Tok
runtime -- the win is file size / load bandwidth only.

Usage: python3 quantize_eval.py [--weights weights_medium_cycle6.bin]
Writes quantize_receipt.json. Local only, nothing pushed.
"""
import argparse, json, math, os, time

import numpy as np

from bpe import sanitize
from cycle6 import FimBPE, eval_all, load_texts, strip_headers
from model2 import forward, load2

CAP = 8192
VARIANTS = [("fp32", None, None), ("int8-tensor", 8, "tensor"),
            ("int8-channel", 8, "channel"), ("int4-tensor", 4, "tensor"),
            ("int4-channel", 4, "channel"), ("int2-channel", 2, "channel"),
            ("1bit-channel", 1, "channel")]


def quantize_matrix(w, bits, mode, axis):
    """Round-trip one matrix through symmetric quantization."""
    if mode == "tensor":
        scale = np.abs(w).max() if bits > 1 else np.abs(w).mean()
        scale = np.asarray(scale, dtype=np.float64)
    else:
        red = tuple(i for i in range(w.ndim) if i != axis)
        scale = (np.abs(w).max(axis=red, keepdims=True) if bits > 1
                 else np.abs(w).mean(axis=red, keepdims=True))
    if bits == 1:
        return np.sign(w) * scale, int(np.prod(scale.shape))
    qmax = 2 ** (bits - 1) - 1
    s = np.where(scale == 0, 1.0, scale / qmax)
    q = np.clip(np.round(w / s), -qmax, qmax)
    return q * s, int(np.prod(scale.shape))


def quantize_params(p, bits, mode):
    """Quantize 2-D matrices; 1-D params stay float32. Returns
    (dequantized params, packed payload bytes incl. scales+1-D)."""
    out, n2d, n1d, nscales = {}, 0, 0, 0
    for k, w in p.items():
        if w.ndim == 2:
            axis = 0 if k == "tok_emb" else 1  # per token / per out-col
            out[k], ns = quantize_matrix(w.astype(np.float64), bits,
                                         mode, axis)
            n2d += w.size; nscales += ns
        else:
            out[k] = w.astype(np.float64); n1d += w.size
    payload = math.ceil(n2d * bits / 8) + 4 * n1d + 4 * nscales
    return out, payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights_medium_cycle6.bin")
    args = ap.parse_args()
    p, cfg, bpe = load2(args.weights)
    bpe = FimBPE(bpe.merges)
    _, held_texts, _, _ = load_texts()
    held = {}
    for label, text in held_texts.items():
        stripped = strip_headers(text)
        toks = np.array(bpe.encode(stripped), dtype=np.int64)[:CAP]
        # chars of the capped prefix, approx via token lengths
        chars = int(sum(len(bpe.tokens[t]) for t in toks))
        held[label] = (toks, chars)
    overhead = os.path.getsize(args.weights) - 4 * sum(
        w.size for w in p.values())
    rows, base = [], None
    for name, bits, mode in VARIANTS:
        t0 = time.time()
        if bits is None:
            pq, payload = {k: w.astype(np.float64) for k, w in p.items()}, \
                4 * sum(w.size for w in p.values())
        else:
            pq, payload = quantize_params(p, bits, mode)
        deq_s = time.time() - t0
        ev = eval_all(pq, cfg, held)
        if base is None:
            base = ev
        rows.append(dict(variant=name, payload_bytes=payload,
                         file_bytes_est=payload + overhead,
                         mean_all10_bpc=ev["mean_all10"],
                         primary_bpc=ev["primary"],
                         author_mean_bpc=ev["author_mean"],
                         delta_mean_bpc=round(ev["mean_all10"]
                                              - base["mean_all10"], 4),
                         dequant_s=round(deq_s, 3)))
        print(rows[-1], flush=True)
    # inference speed: float32 forward, baseline vs int8-dequantized
    ctx = np.random.default_rng(0).integers(0, cfg["vocab"], (1, 128))
    speeds = {}
    for name, pp in (("fp32", p),
                     ("int8-channel-deq",
                      quantize_params(p, 8, "channel")[0])):
        p32 = {k: w.astype(np.float32) for k, w in pp.items()}
        forward(p32, cfg, ctx)
        t0 = time.time()
        for _ in range(20):
            forward(p32, cfg, ctx)
        speeds[name] = round(20 * 128 / (time.time() - t0))
    receipt = dict(weights=args.weights, cap_tokens_per_stream=CAP,
                   header_overhead_bytes=overhead, rows=rows,
                   forward_tok_per_s_seq128=speeds,
                   note="compute stays float32 post-dequant; no speed "
                        "gain without int kernels in Tok runtime")
    json.dump(receipt, open("quantize_receipt.json", "w"), indent=1)
    print(json.dumps(speeds), "wrote quantize_receipt.json")


if __name__ == "__main__":
    main()
