"""Tok Q2 loader (tok_ai_mini_q2.tok) parity vs Python int8_pack.

Builds the Tok binary if missing/stale, packs small fixtures with
pack_params, and checks: --dump weight parity (sum/sumsq/samples vs
load_int8 flattened in model2.order), --logits parity vs forward on
dequantized params, --greedy KV-cache incremental ids vs Python
greedy full-forward argmax, and REFUSE exits for bad magic / CRC /
truncated / trailing / bad axis / bad n_scales (CRC fixed up where
needed so the specific guard is what fires).
"""
import binascii, os, struct, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from bpe import BPE
from int8_pack import load_int8, pack_params
from model2 import forward, init_params, order

ELF = "./tok_ai_mini_q2.elf"
# rust/tok cycle-6 shape family: rope+tied+relu+LN, small dims
SMALL = dict(vocab=97, d=32, layers=2, heads=4, ctx=64, mlp=64,
             rope=1, tied=1, act="relu", rms=0)
# second shape: swiglu+rms+untied+pos_emb (flags exercise)
ALT = dict(vocab=97, d=24, layers=1, heads=3, ctx=32, mlp=48,
           rope=0, tied=0, act="swiglu", rms=1)


def build():
    src, elf = "tok_ai_mini_q2.tok", "tok_ai_mini_q2.elf"
    if not os.path.exists(elf) or \
            os.path.getmtime(src) > os.path.getmtime(elf):
        subprocess.check_call(
            [sys.executable, "../tok-lang/tokc.py", src,
             "--target", "x86_64", "--exe", "-o", "tok_ai_mini_q2"])


def run(*args):
    return subprocess.run([ELF, *args], capture_output=True, text=True)


def fixture(cfg, seed=3, scale=1.0):
    p = init_params(cfg, np.random.default_rng(seed))
    if scale != 1.0:  # sharper logits: non-degenerate greedy path
        p = {k: v * scale for k, v in p.items()}
    td = tempfile.mkdtemp()
    path = os.path.join(td, "m.int8.bin")
    pack_params(p, cfg, BPE([]), path)
    return p, path


def flat(pq, cfg):
    return np.concatenate([pq[k].ravel() for k in order(cfg)])


def check_dump(cfg, seed=3):
    build()
    _, path = fixture(cfg, seed)
    pq, cfgq, _ = load_int8(path)
    assert cfgq == cfg
    w = flat(pq, cfg).astype(np.float64)
    out = run("--dump", path)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.strip().split("\n")
    head = [int(x) for x in lines[0].split()]
    assert head[:6] == [cfg["vocab"], cfg["d"], cfg["layers"],
                        cfg["heads"], cfg["ctx"], cfg["mlp"]], head
    assert head[9] == len(w), head
    vals = [float(x) for x in lines[1].split()]
    ref = [w.sum(), (w * w).sum(), w[0], w[1], w[len(w) // 2], w[-1]]
    for got, want in zip(vals, ref):
        assert abs(got - want) <= 1e-4 * max(1.0, abs(want)), \
            (got, want)
    print("dump parity ok", cfg["act"], "params", len(w),
          "sum", vals[0], "ref", ref[0])


def test_dump_parity_both_shapes():
    check_dump(SMALL)
    check_dump(ALT, seed=5)


def test_logits_and_greedy_kv_parity():
    build()
    _, path = fixture(SMALL, scale=8.0)
    pq, cfg, bpe = load_int8(path)
    prompt = "fn main() { let x = "
    ids = bpe.encode(prompt)
    ref = forward(pq, cfg, np.array([ids]))[0][0, -1]
    out = run("--logits", path, prompt)
    assert out.returncode == 0, out.stdout + out.stderr
    tok = np.array([float(x) for x in out.stdout.split()])
    assert len(tok) == len(ref)
    assert np.abs(tok - ref).max() < 1e-3, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()
    # greedy: Tok KV-cache step_token vs Python full forward each step
    out = run("--greedy", path, prompt, "16")
    assert out.returncode == 0, out.stdout + out.stderr
    got = [int(x) for x in out.stdout.split()]
    want, cur = [], list(ids)
    for _ in range(16):
        lg = forward(pq, cfg, np.array([cur[-cfg["ctx"]:]]))[0][0, -1]
        nxt = int(np.argmax(lg))
        want.append(nxt)
        cur.append(nxt)
    assert got == want, (got, want)
    print("logits maxdiff", float(np.abs(tok - ref).max()),
          "greedy16 exact", got)


def _fix_crc(raw):
    raw = bytearray(raw)
    raw[-4:] = struct.pack("<I", binascii.crc32(bytes(raw[:-4]))
                           & 0xFFFFFFFF)
    return bytes(raw)


def test_refusals():
    build()
    _, path = fixture(SMALL)
    raw = open(path, "rb").read()
    cases = {}
    cases["magic"] = b"TOKGPT99" + raw[8:]          # unknown magic
    # (TOKGPT02/01 are legacy-accepted by design, not refused)
    bad = bytearray(raw); bad[-10] ^= 0xFF
    cases["crc"] = bytes(bad)                        # payload flip
    cases["truncated"] = raw[:-20]
    cases["trailing"] = _fix_crc(raw[:-4] + b"\x00" * 3 + raw[-4:])
    # first tensor header: after magic/cfg/merges(0)/n_tokens/tokens.
    # BPE([]) tokens are the 97 base chars, 1 byte each.
    off = 8 + 28 + 4 + 4 + 97 * 2
    assert raw[off] == 1                             # tok_emb int8
    bad = bytearray(raw); bad[off + 1] = 9           # axis
    cases["axis"] = _fix_crc(bytes(bad))
    bad = bytearray(raw); bad[off + 2] ^= 0x01       # n_scales
    cases["n-scales"] = _fix_crc(bytes(bad))
    bad = bytearray(raw); bad[off] = 7               # kind
    cases["kind"] = _fix_crc(bytes(bad))
    for want, blob in cases.items():
        p2 = path + "." + want
        open(p2, "wb").write(blob)
        out = run("--dump", p2)
        assert out.returncode != 0, (want, out.stdout)
        assert out.stdout.startswith("REFUSE"), (want, out.stdout)
        # a truncated file's last 4 bytes are payload, so CRC
        # refusal is the correct first guard there
        expect = "crc" if want == "truncated" else want
        assert expect in out.stdout, (want, out.stdout)
        print("refuse ok", want, out.stdout.strip(),
              "exit", out.returncode)


def test_real_rust_pack_if_present():
    # 1M-param rust phase1 pack from the sibling repo, if present:
    # dump parity at real scale (weights gitignored, may be absent)
    build()
    path = "../rust-ai-mini/weights_rust_phase1.int8.bin"
    if not os.path.exists(path):
        print("skip real pack (absent)")
        return
    sys.path.insert(0, "../rust-ai-mini")
    pq, cfg, _ = load_int8(path)
    w = flat(pq, cfg).astype(np.float64)
    out = run("--dump", path)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.strip().split("\n")
    assert int(lines[0].split()[9]) == 1024000, lines[0]
    vals = [float(x) for x in lines[1].split()]
    assert abs(vals[0] - w.sum()) <= 1e-4 * abs(w.sum())
    assert abs(vals[1] - (w * w).sum()) <= 1e-4 * (w * w).sum()
    print("real rust pack dump parity ok sum", vals[0],
          "ref", float(w.sum()))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
