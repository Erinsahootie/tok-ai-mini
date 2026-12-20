"""Resumable Hugging Face streaming trainer for tok-ai-mini (v6+).

Erin's shape: stream programming data in ~1.5 GB slices; for each
slice train, checkpoint, evaluate, then prune the raw slice so disk
does not accumulate datasets.  This trainer never needs the whole
slice in RAM or on disk at once:

* Sources are read sequentially through the HF datasets-server rows
  API (100 rows/page, no token, ungated datasets only).  Per-dataset
  offsets live in ``stream_state/state.json``.
* Work is transactional in chunks (default 1,000 fetched rows).
  A chunk is spooled to ``stream_state/raw_slice.jsonl``, filtered,
  exact/near deduped, encoded, trained on, checkpointed
  (params + Adam moments + RNG + offsets + counters), and only
  then is the raw spool pruned.  Kill it mid-chunk and the offsets
  have not advanced: the next run prunes the stale spool and
  refetches that chunk.  Kill it between chunks and it resumes
  exactly where it stopped.
* A slice completes when fetched source bytes reach --slice-gb
  (default 1.5 GB).  Slice completion exports
  ``checkpoints/weights6_sliceNNNN.bin``, evaluates held-out sets,
  appends a history record, resets the slice counters, and (with
  --slices N / --forever) starts the next slice.
* Compute honesty: a 1.5 GB slice is ~500M BPE tokens; this 158k
  model on CPU cannot do an epoch over it in a sitting.  The slice
  is the ingestion/dedup/checkpoint unit; training samples a fixed
  compute budget per slice (--steps-per-slice, spread across chunks
  in proportion to bytes).  Raise it on Joel's box.  Every fetched
  example is still filtered/deduped/counted, and offsets advance
  past it, so the stream genuinely moves through the datasets.
* Replay: 35% of batches come from the original corpus + Tok
  synthetic/Dr Useful train blocks, so streaming general code does
  not wash out Tok (catastrophic-forgetting guard, same idea as
  train.py --extra).
* Held-out: every 100th row per dataset (row index % 100 == 99)
  that passes filters is reserved, never trained on, and persisted
  as tokens for per-slice eval, alongside the original last-4%
  held-out and the Tok synthetic held-out from v3-v5.

Gated datasets are refused, not worked around: bigcode/the-stack-smol
and the-stack-v2 stay out until Erin accepts terms and provides a
token through the Secure Vault (see STACK.md).

Usage:
  python3 stream_train.py --dry-run --max-examples 500
  python3 stream_train.py --max-examples 8000 --steps-per-chunk 30
  python3 stream_train.py                  # one full 1.5 GB slice
  python3 stream_train.py --forever        # slice after slice
  python3 stream_train.py --eval weights6.bin
"""
import argparse, collections, hashlib, json, os, re, sys, time
import urllib.error, urllib.parse, urllib.request

import numpy as np

from bpe import BPE, sanitize
from model2 import backward, export2, flags_of, forward, generate2, load2
from train2 import eval_bpc
from train3 import PROMPTS, eval_bpc_tokens, load_original, load_synthetic
from train5 import load_dr

# ---------------------------------------------------------------- datasets
# License/gated verified against the HF API 2026-12-19.  The trainer
# re-verifies gated==False at startup and skips anything that changes.
DATASETS = {
    "magicoder": dict(
        repo="ise-uiuc/Magicoder-OSS-Instruct-75K", license="MIT",
        rows=75197, q="problem", a="solution", lang="lang",
        note="OSS-instruct pairs seeded from permissive code"),
    "codefeedback": dict(
        repo="m-a-p/CodeFeedback-Filtered-Instruction", license="Apache-2.0",
        rows=156526, q="query", a="answer", lang="lang",
        note="filtered multi-turn code instruction"),
    "codealpaca": dict(
        repo="sahil2801/CodeAlpaca-20k", license="CC-BY-4.0",
        rows=20022, q="instruction", a="output", extra="input", lang=None,
        note="attribution: CodeAlpaca-20k (sahil2801)"),
    "tokenbender": dict(
        repo="TokenBender/code_instructions_122k_alpaca_style",
        license="Apache-2.0", rows=121959,
        q="instruction", a="output", extra="input", lang=None,
        note="alpaca-style code instructions"),
    "python500k": dict(
        repo="jtatman/python-code-dataset-500k", license="MIT",
        rows=559515, q="instruction", a="output", lang=None,
        note="python instruction/output, 1.46 GB uncompressed"),
}
GATED_REFUSED = {
    "stack-smol": "bigcode/the-stack-smol (gated-auto; Erin terms + token via Secure Vault, see STACK.md)",
    "stack-v2": "bigcode/the-stack-v2 (gated, IDs-only + S3, see STACK.md)",
}
DEFAULT_DATASETS = "magicoder,codefeedback,codealpaca,tokenbender,python500k"

LANGS = {
    "python", "javascript", "typescript", "java", "c", "c++", "cpp",
    "c#", "go", "rust", "ruby", "php", "swift", "kotlin", "scala",
    "shell", "bash", "sql", "html", "css", "r", "perl", "lua",
    "haskell", "assembly", "asm", "objective-c", "dart", "groovy",
    "matlab", "julia", "elixir", "erlang", "clojure", "lisp",
}
SECRET_RE = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|"
    r"sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"(api[_-]?key|password|secret|token)\s*[:=]\s*['\"][^'\"]{8,}['\"])",
    re.I)
CODE_HINT = re.compile(
    r"(```|\bdef |\bclass |\bfunction\b|\bimport\b|\breturn\b|"
    r"[{}();=<>]|\bfn |\blet |\bvar |\bconst )")


def format_row(spec, row):
    """Row -> (instruction, response, lang) or None if fields missing."""
    q = str(row.get(spec["q"]) or "").strip()
    a = str(row.get(spec["a"]) or "").strip()
    extra = str(row.get(spec.get("extra") or "") or "").strip()
    if extra and extra.lower() not in ("none", "noinput", "<noinput>"):
        q = q + "\n" + extra
    lang = str(row.get(spec.get("lang") or "") or "").strip().lower()
    if not q or not a:
        return None
    return q, a, lang


def filter_reason(q, a, lang):
    """None = accept; otherwise a short rejection reason."""
    if lang and lang not in LANGS:
        return "lang"
    text = q + "\n" + a
    if len(q) < 12 or len(a) < 40:
        return "short"
    if len(text) > 24000:
        return "long"
    printable = sum(1 for c in text if c in "\n\t" or 32 <= ord(c) < 127)
    if printable / len(text) < 0.92:
        return "nonprintable"
    if SECRET_RE.search(text):
        return "secret"
    if not CODE_HINT.search(a):
        return "nocode"
    lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
    if lines:
        dup = 1 - len(set(lines)) / len(lines)
        if dup > 0.55:
            return "repetitive"
        if sum(len(ln) for ln in lines) / len(lines) > 300:
            return "minified"
    return None


def render(q, a):
    return ("\x00<instruction>\n" + q[:1200].strip() +
            "\n<response>\n" + a[:4800].strip() + "\n")


def norm_hash(text):
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode()).hexdigest()[:24]


# ---------------------------------------------------------------- HF fetch
def http_json(url, retries=5):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "tok-ai-mini-stream/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:  # hard stop for this run, do not hammer
                raise RuntimeError(
                    "HF datasets-server rate-limited (429); state is "
                    "checkpointed, rerun later to resume") from e
            if e.code in (401, 403):
                raise RuntimeError(
                    f"HF refused {url.split('?')[0]} with {e.code} "
                    "(gated/private?); refusing to work around it") from e
            time.sleep(2 ** attempt)
        except Exception as e:  # transient network
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"HF fetch failed after {retries} tries: {last}")


def verify_ungated(spec):
    info = http_json("https://huggingface.co/api/datasets/" + spec["repo"])
    if info.get("gated") or info.get("private"):
        return False
    tags = [t for t in info.get("tags", []) if t.startswith("license:")]
    spec["license_tags"] = tags
    return True


def fetch_page(spec, offset, length=100):
    u = ("https://datasets-server.huggingface.co/rows?dataset=" +
         urllib.parse.quote(spec["repo"], safe="") +
         f"&config=default&split=train&offset={offset}&length={length}")
    data = http_json(u)
    return [r["row"] for r in data.get("rows", [])]


# ---------------------------------------------------------------- state
def atomic_write(path, data_bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data_bytes)
    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=1).encode())


def default_state(names):
    return dict(
        version=1, slice_index=1, slice_bytes=0, slice_fetched=0,
        slice_accepted=0, slice_heldout=0, slice_steps=0,
        offsets={n: 0 for n in names}, exhausted=[],
        totals=dict(fetched=0, accepted=0, heldout=0, dedup=0,
                    filtered=0, source_bytes=0, pruned_bytes=0, steps=0),
        per_dataset={n: dict(fetched=0, accepted=0, heldout=0,
                             dedup=0, filtered=0, bytes=0) for n in names},
        filter_reasons={}, slice_baseline=None, history=[],
        heldout_chars=0, heldout_examples=0, adam_step=0,
    )


class Streamer:
    def __init__(self, args):
        self.args = args
        self.dir = args.state_dir
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs("checkpoints", exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        self.ckpt_path = os.path.join(self.dir, "checkpoint.npz")
        self.seen_path = os.path.join(self.dir, "seen_hashes.txt")
        self.raw_path = os.path.join(self.dir, "raw_slice.jsonl")
        self.held_path = os.path.join(self.dir, "heldout_tokens.npy")
        self.names = [n.strip() for n in args.datasets.split(",") if n.strip()]
        for n in self.names:
            if n in GATED_REFUSED:
                raise SystemExit(f"refusing gated dataset {n}: {GATED_REFUSED[n]}")
            if n not in DATASETS:
                raise SystemExit(f"unknown dataset {n}; choose from {sorted(DATASETS)}")
        self.slice_bytes_target = int(args.slice_gb * 1_000_000_000)
        self.bpe = BPE.load("bpe512.json")
        assert self.bpe.vocab == 512
        self.load_state()
        self.load_seen()
        self.load_params()
        self.replay = None
        self.orig_data = None
        self.syn_held = None

    # ---- persistence
    def load_state(self):
        if os.path.exists(self.state_path) and not self.args.reset:
            self.state = json.load(open(self.state_path))
            for n in self.names:  # datasets added later start at 0
                self.state["offsets"].setdefault(n, 0)
                self.state["per_dataset"].setdefault(
                    n, dict(fetched=0, accepted=0, heldout=0, dedup=0,
                            filtered=0, bytes=0))
            print(f"resume: slice {self.state['slice_index']} "
                  f"{self.state['slice_bytes']/1e9:.3f} GB fetched, "
                  f"offsets {self.state['offsets']}, "
                  f"total steps {self.state['totals']['steps']}")
        else:
            self.state = default_state(self.names)
            print("fresh stream state")
        # stale raw spool from a killed chunk: offsets never advanced
        # past it, so prune and refetch rather than double-train.
        if os.path.exists(self.raw_path) and not self.args.keep_raw:
            n = os.path.getsize(self.raw_path)
            os.remove(self.raw_path)
            if n:
                print(f"pruned stale raw spool {n} bytes from interrupted chunk")

    def save_state(self):
        atomic_json(self.state_path, self.state)

    def load_seen(self):
        self.seen = set()
        if os.path.exists(self.seen_path) and not self.args.reset:
            self.seen = set(open(self.seen_path).read().split())
        else:
            # seed with the 200+200 pairs already trained in v1/v2 era
            seeded = 0
            for fn in ("magicoder_sample.txt", "codefeedback_sample.txt"):
                if not os.path.exists(fn):
                    continue
                for block in re.split(r"(?=<instruction>)", open(fn).read()):
                    if "<response>" in block:
                        q, a = block.split("<response>", 1)
                        q = q.replace("<instruction>", "").strip()
                        self.seen.add("e:" + norm_hash(q + "\n" + a.strip()))
                        self.seen.add("i:" + norm_hash(q))
                        seeded += 1
            print(f"dedup seeded with {seeded} previously-trained pairs")
        print(f"dedup hashes loaded: {len(self.seen)}")

    def append_seen(self, hashes):
        if not hashes:
            return
        with open(self.seen_path, "a") as f:
            f.write("\n".join(hashes) + "\n")
        self.seen.update(hashes)

    def load_params(self):
        if os.path.exists(self.ckpt_path) and not self.args.reset:
            z = np.load(self.ckpt_path)
            meta = json.loads(str(z["meta"]))
            self.cfg = meta["cfg"]
            self.p = {k[2:]: z[k].astype(np.float64) for k in z.files
                      if k.startswith("p:")}
            self.m = {k[2:]: z[k].astype(np.float64) for k in z.files
                      if k.startswith("m:")}
            self.v = {k[2:]: z[k].astype(np.float64) for k in z.files
                      if k.startswith("v:")}
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = meta["rng_state"]
            print(f"checkpoint loaded: adam_step {self.state['adam_step']}, "
                  f"cfg flags {flags_of(self.cfg)}")
        else:
            self.p, self.cfg, _ = load2(self.args.init)
            self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
            self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
            self.rng = np.random.default_rng(20261219)
            print(f"init from {self.args.init}: flags {flags_of(self.cfg)}, "
                  f"params {sum(v.size for v in self.p.values())}")

    def save_checkpoint(self):
        meta = dict(cfg=self.cfg, rng_state=self.rng.bit_generator.state,
                    adam_step=self.state["adam_step"])
        arrays = {"meta": np.array(json.dumps(meta))}
        for prefix, d in (("p:", self.p), ("m:", self.m), ("v:", self.v)):
            for k, v in d.items():
                arrays[prefix + k] = v.astype(np.float32)
        tmp = self.ckpt_path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, self.ckpt_path)
        # usable weights after every chunk, atomically
        tmpw = self.args.out + ".tmp"
        export2(self.p, self.cfg, self.bpe, tmpw)
        os.replace(tmpw, self.args.out)

    # ---- replay + eval sets (cached tokenisation)
    def load_replay(self):
        if self.replay is not None:
            return
        cache = os.path.join(self.dir, "replay_tokens.npz")
        srcs = ["corpus.txt", "instruct_mix.txt",
                "corpus-tok-synthetic/corpus_tok_synthetic.txt",
                "corpus-tok-dr-useful/corpus_tok_dr_useful.txt"]
        sig = {s: [os.path.getsize(s), int(os.path.getmtime(s))] for s in srcs}
        if os.path.exists(cache) and not self.args.reset:
            z = np.load(cache)
            if json.loads(str(z["sig"])) == sig:
                self.orig_data = {k: z[k] for k in
                                  ("code", "inst", "held_code", "held_inst")}
                self.orig_data["held_chars"] = int(z["held_chars"])
                self.replay = dict(original=z["replay_original"],
                                   tok=z["replay_tok"])
                self.syn_held = (z["syn_held"], int(z["syn_held_chars"]))
                print("replay tokens from cache")
                return
        data = load_original(self.bpe)
        syn_tok, syn_inst, syn_held_text = load_synthetic()
        dr_tok, dr_inst, _ = load_dr()
        enc = lambda t: np.array(self.bpe.encode(t), dtype=np.int64)
        self.orig_data = data
        self.replay = dict(
            original=np.concatenate([data["code"], data["inst"]]),
            tok=np.concatenate([enc(syn_tok + syn_inst + dr_tok + dr_inst)]))
        self.syn_held = (enc(syn_held_text), len(sanitize(syn_held_text)))
        np.savez(cache, sig=np.array(json.dumps(sig)),
                 held_chars=data["held_chars"],
                 syn_held=self.syn_held[0], syn_held_chars=self.syn_held[1],
                 replay_original=self.replay["original"],
                 replay_tok=self.replay["tok"],
                 **{k: data[k] for k in ("code", "inst", "held_code", "held_inst")})
        print(f"replay: original {len(self.replay['original'])} toks, "
              f"tok {len(self.replay['tok'])} toks")

    def heldout_tokens(self):
        if os.path.exists(self.held_path):
            return np.load(self.held_path)
        return np.array([], dtype=np.int64)

    def evaluate(self, label, p=None, cfg=None):
        self.load_replay()
        p = self.p if p is None else p
        cfg = self.cfg if cfg is None else cfg
        out = {}
        obpc, _ = eval_bpc(p, cfg, self.orig_data)
        out["original_bpc"] = round(float(obpc), 4)
        tbpc, _ = eval_bpc_tokens(p, cfg,
                                  self.syn_held[0], self.syn_held[1])
        out["tok_synthetic_bpc"] = round(float(tbpc), 4)
        held = self.heldout_tokens()
        if len(held) > self.cfg["ctx"] + 1 and self.state["heldout_chars"]:
            hbpc, hnll = eval_bpc_tokens(
                p, cfg, held[:120000], self.state["heldout_chars"])
            out["hf_heldout_bpc"] = round(float(hbpc), 4)
            out["hf_heldout_nll"] = round(float(hnll), 4)
            out["hf_heldout_examples"] = self.state["heldout_examples"]
        print(label, json.dumps(out))
        return out

    # ---- one chunk: fetch -> spool -> filter/dedup -> encode
    def fetch_chunk(self, want):
        """Round-robin pages across datasets. Returns (texts, held_texts,
        stats, new_hashes, offsets_after). Does not mutate state."""
        offsets = dict(self.state["offsets"])
        exhausted = set(self.state["exhausted"])
        texts, held_texts, hashes = [], [], []
        stats = collections.Counter()
        reasons = collections.Counter()
        per = {n: collections.Counter() for n in self.names}
        spool = open(self.raw_path, "a") if not self.args.dry_run else None
        fetched = 0
        active = [n for n in self.names if n not in exhausted]
        while fetched < want and active:
            for name in list(active):
                if fetched >= want:
                    break
                spec = DATASETS[name]
                if offsets[name] >= spec["rows"]:
                    exhausted.add(name); active.remove(name); continue
                length = min(100, want - fetched, spec["rows"] - offsets[name])
                rows = fetch_page(spec, offsets[name], length)
                if not rows:
                    exhausted.add(name); active.remove(name); continue
                for i, row in enumerate(rows):
                    row_idx = offsets[name] + i
                    raw = json.dumps(row, ensure_ascii=False)
                    nbytes = len(raw.encode())
                    stats["fetched"] += 1; stats["bytes"] += nbytes
                    per[name]["fetched"] += 1; per[name]["bytes"] += nbytes
                    if spool:
                        spool.write(raw + "\n")
                    fmt = format_row(spec, row)
                    if fmt is None:
                        stats["filtered"] += 1; per[name]["filtered"] += 1
                        reasons["missing"] += 1; continue
                    q, a, lang = fmt
                    reason = filter_reason(q, a, lang)
                    if reason:
                        stats["filtered"] += 1; per[name]["filtered"] += 1
                        reasons[reason] += 1; continue
                    eh, ih = "e:" + norm_hash(q + "\n" + a), "i:" + norm_hash(q)
                    if eh in self.seen or ih in self.seen or \
                            eh in hashes or ih in hashes:
                        stats["dedup"] += 1; per[name]["dedup"] += 1; continue
                    hashes += [eh, ih]
                    if row_idx % 100 == 99:  # reserved held-out, never trained
                        held_texts.append(render(q, a))
                        stats["heldout"] += 1; per[name]["heldout"] += 1
                    else:
                        texts.append(render(q, a))
                        stats["accepted"] += 1; per[name]["accepted"] += 1
                offsets[name] += len(rows)
                fetched += len(rows)
        if spool:
            spool.close()
        return texts, held_texts, stats, reasons, per, hashes, offsets, exhausted

    # ---- training
    def train_steps(self, hf_tokens, steps):
        if steps <= 0 or len(hf_tokens) < self.cfg["ctx"] + 2:
            return None
        self.load_replay()
        B, T = 32, self.cfg["ctx"]
        losses = []
        for _ in range(steps):
            self.state["adam_step"] += 1
            self.state["slice_steps"] += 1
            self.state["totals"]["steps"] += 1
            r = self.rng.random()
            src = (hf_tokens if r < 0.65 else
                   self.replay["original"] if r < 0.85 else self.replay["tok"])
            starts = self.rng.integers(0, len(src) - T - 1, B)
            idx = np.stack([src[s:s + T] for s in starts])
            tgt = np.stack([src[s + 1:s + T + 1] for s in starts])
            loss, cache = forward(self.p, self.cfg, idx, tgt)
            g = backward(self.p, self.cfg, idx, tgt, cache)
            norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
            if norm > 1.0:
                for k in g:
                    g[k] *= 1.0 / norm
            # cosine within the slice's compute budget, floor 10%
            frac = min(1.0, self.state["slice_steps"] /
                       max(1, self.args.steps_per_slice))
            lr = self.args.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
            t = self.state["adam_step"]
            for k in self.p:
                gg = np.clip(g[k], -1, 1)
                self.m[k] = 0.9 * self.m[k] + 0.1 * gg
                self.v[k] = 0.999 * self.v[k] + 0.001 * gg * gg
                mh = self.m[k] / (1 - 0.9 ** t)
                vh = self.v[k] / (1 - 0.999 ** t)
                self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            losses.append(float(loss))
        return float(np.mean(losses)), float(losses[-1])

    def prune_raw(self):
        if self.args.keep_raw or not os.path.exists(self.raw_path):
            return 0
        n = os.path.getsize(self.raw_path)
        os.remove(self.raw_path)
        self.state["totals"]["pruned_bytes"] += n
        return n

    # ---- main loop
    def run(self):
        if not self.args.skip_verify:
            for name in self.names:
                spec = DATASETS[name]
                if not verify_ungated(spec):
                    print(f"SKIP {name}: {spec['repo']} is gated/private now")
                    self.state["exhausted"] = sorted(
                        set(self.state["exhausted"]) | {name})
                else:
                    print(f"dataset {name}: {spec['repo']} license "
                          f"{spec['license']} tags {spec.get('license_tags')} "
                          f"rows {spec['rows']} offset {self.state['offsets'][name]}")
        session_fetched = session_steps = 0
        slices_done = 0
        while True:
            if self.args.max_examples and session_fetched >= self.args.max_examples:
                break
            if self.args.max_steps and session_steps >= self.args.max_steps:
                break
            want = self.args.chunk_examples
            if self.args.max_examples:
                want = min(want, self.args.max_examples - session_fetched)
            t0 = time.time()
            (texts, held_texts, stats, reasons, per, hashes,
             offsets, exhausted) = self.fetch_chunk(want)
            if stats["fetched"] == 0:
                print("all datasets exhausted")
                break
            # held-out first so the slice baseline scores the same set
            if held_texts and not self.args.dry_run:
                held_tokens = np.array(
                    self.bpe.encode("".join(held_texts)), dtype=np.int64)
                old = self.heldout_tokens()
                merged = np.concatenate([old, held_tokens])[-400000:]
                np.save(self.held_path + ".tmp.npy", merged)
                os.replace(self.held_path + ".tmp.npy", self.held_path)
                self.state["heldout_chars"] += sum(
                    len(sanitize(t)) for t in held_texts)
                self.state["heldout_examples"] += len(held_texts)
            if self.state["slice_baseline"] is None and not self.args.dry_run:
                # snapshot slice-start weights: held-out grows during the
                # slice, so slice-end eval re-scores this exact baseline
                # on the full held-out set for a fair comparison.
                export2(self.p, self.cfg, self.bpe,
                        f"checkpoints/baseline_slice"
                        f"{self.state['slice_index']:04d}.bin")
                self.state["slice_baseline"] = self.evaluate(
                    f"slice {self.state['slice_index']} baseline ({self.args.init})")
            hf_text = "".join(texts)
            hf_tokens = np.array(self.bpe.encode(hf_text), dtype=np.int64)
            if self.args.steps_per_chunk:
                steps = self.args.steps_per_chunk
            else:
                steps = max(1, round(self.args.steps_per_slice *
                                     stats["bytes"] / self.slice_bytes_target))
            if self.args.max_steps:
                steps = min(steps, self.args.max_steps - session_steps)
            loss = None
            if not self.args.dry_run:
                loss = self.train_steps(hf_tokens, steps)
                session_steps += steps
            # commit chunk: offsets/counters/hashes/checkpoint, then prune
            session_fetched += stats["fetched"]
            if not self.args.dry_run:
                self.state["offsets"] = offsets
                self.state["exhausted"] = sorted(exhausted)
                self.state["slice_bytes"] += stats["bytes"]
                self.state["slice_fetched"] += stats["fetched"]
                self.state["slice_accepted"] += stats["accepted"]
                self.state["slice_heldout"] += stats["heldout"]
                for k in ("fetched", "accepted", "heldout", "dedup", "filtered"):
                    self.state["totals"][k] += stats[k]
                self.state["totals"]["source_bytes"] += stats["bytes"]
                for n in self.names:
                    for k in ("fetched", "accepted", "heldout", "dedup",
                              "filtered", "bytes"):
                        self.state["per_dataset"][n][k] += per[n][k]
                for reason, c in reasons.items():
                    self.state["filter_reasons"][reason] = \
                        self.state["filter_reasons"].get(reason, 0) + c
                self.append_seen(hashes)
                self.save_checkpoint()
                self.save_state()
            pruned = self.prune_raw() if not self.args.dry_run else 0
            print(f"chunk fetched {stats['fetched']} accepted {stats['accepted']} "
                  f"heldout {stats['heldout']} dedup {stats['dedup']} "
                  f"filtered {stats['filtered']} {dict(reasons)} "
                  f"bytes {stats['bytes']} tokens {len(hf_tokens)} "
                  f"steps {0 if self.args.dry_run else steps} "
                  f"loss {loss} slice {self.state['slice_bytes']/1e9:.4f}/"
                  f"{self.args.slice_gb} GB pruned {pruned}B "
                  f"{time.time()-t0:.0f}s", flush=True)
            if self.args.dry_run:
                break
            if self.state["slice_bytes"] >= self.slice_bytes_target:
                self.finish_slice()
                slices_done += 1
                if not self.args.forever and slices_done >= self.args.slices:
                    break
        if not self.args.dry_run:
            final = self.evaluate("session end")
            self.write_report(final)
            for prompt in PROMPTS[:2]:
                print("---", repr(prompt[:40]))
                print(generate2(self.p, self.cfg, self.bpe, prompt, 60, 0.8, seed=7))
        print(f"done: session fetched {session_fetched} steps {session_steps} "
              f"slice {self.state['slice_index']} at "
              f"{self.state['slice_bytes']/1e9:.4f} GB, totals {self.state['totals']}")

    def finish_slice(self):
        idx = self.state["slice_index"]
        ev = self.evaluate(f"slice {idx} end")
        base_path = f"checkpoints/baseline_slice{idx:04d}.bin"
        if os.path.exists(base_path):
            bp, bcfg, _ = load2(base_path)
            self.state["slice_baseline"] = self.evaluate(
                f"slice {idx} baseline re-scored on full held-out", bp, bcfg)
        slice_weights = f"checkpoints/weights6_slice{idx:04d}.bin"
        export2(self.p, self.cfg, self.bpe, slice_weights)
        record = dict(
            slice=idx, bytes=self.state["slice_bytes"],
            fetched=self.state["slice_fetched"],
            accepted=self.state["slice_accepted"],
            heldout=self.state["slice_heldout"],
            steps=self.state["slice_steps"],
            baseline=self.state["slice_baseline"], eval=ev,
            weights=slice_weights, offsets=dict(self.state["offsets"]),
            finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.state["history"].append(record)
        print("SLICE COMPLETE", json.dumps(record))
        self.state.update(slice_index=idx + 1, slice_bytes=0, slice_fetched=0,
                          slice_accepted=0, slice_heldout=0, slice_steps=0,
                          slice_baseline=None)
        self.save_checkpoint()
        self.save_state()
        pruned = self.prune_raw()
        print(f"raw slice pruned ({pruned} bytes spool); checkpoint {slice_weights}")

    def write_report(self, final_eval):
        report = dict(
            model="tok-ai-mini v6 (streaming)", init=self.args.init,
            out=self.args.out, slice_gb=self.args.slice_gb,
            slice_index=self.state["slice_index"],
            slice_bytes=self.state["slice_bytes"],
            slice_progress=round(self.state["slice_bytes"] /
                                 self.slice_bytes_target, 6),
            offsets=self.state["offsets"], exhausted=self.state["exhausted"],
            totals=self.state["totals"], per_dataset=self.state["per_dataset"],
            filter_reasons=self.state["filter_reasons"],
            heldout_examples=self.state["heldout_examples"],
            slice_baseline=self.state["slice_baseline"], eval=final_eval,
            history=self.state["history"],
            datasets={n: {k: DATASETS[n][k] for k in
                          ("repo", "license", "rows", "note")}
                      for n in self.names},
            gated_refused=GATED_REFUSED,
            updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json("stream_report.json", report)
        print("wrote stream_report.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--init", default="weights5.bin")
    ap.add_argument("--out", default="weights6.bin")
    ap.add_argument("--state-dir", default="stream_state")
    ap.add_argument("--datasets", default=DEFAULT_DATASETS)
    ap.add_argument("--slice-gb", type=float, default=1.5,
                    help="source GB per slice (default 1.5)")
    ap.add_argument("--slices", type=int, default=1)
    ap.add_argument("--forever", action="store_true",
                    help="keep slicing until datasets exhausted")
    ap.add_argument("--chunk-examples", type=int, default=1000)
    ap.add_argument("--steps-per-slice", type=int, default=4000,
                    help="training compute budget per slice")
    ap.add_argument("--steps-per-chunk", type=int, default=0,
                    help="override steps/chunk (bounded sessions)")
    ap.add_argument("--max-examples", type=int, default=0,
                    help="stop after N fetched rows this session (resumable)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dry-run", action="store_true",
                    help="fetch/filter one chunk, no train/state advance")
    ap.add_argument("--keep-raw", action="store_true",
                    help="do not prune raw spool (default: prune)")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--reset", action="store_true",
                    help="discard stream state and start over from --init")
    ap.add_argument("--eval", metavar="WEIGHTS",
                    help="evaluate a weights file on held-out sets and exit")
    args = ap.parse_args()
    if os.path.basename(args.out) in ("weights.bin", "weights2.bin",
                                      "weights3.bin", "weights4.bin",
                                      "weights5.bin"):
        raise SystemExit("refusing to overwrite shipped weights")
    s = Streamer(args)
    if args.eval:
        s.p, s.cfg, _ = load2(args.eval)
        s.evaluate(args.eval)
        return
    s.run()


if __name__ == "__main__":
    main()
