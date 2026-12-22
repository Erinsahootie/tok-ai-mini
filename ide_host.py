"""IDE host embedding prototype (round T, local only, 2026-12-22).

The host-side half of the ide_fim seam: what tok-native-ide /
tok-web-ide would own if Erin turns autocomplete on. NOT wired
into either IDE yet; this is the reference state machine + flag
the Tok host mirrors, unit-tested with stub backends. Design
and rollout: IDE_HOST.md.

Flag default OFF: HostConfig.enabled=False, and GhostSession
never calls the backend while disabled -- no pack load, no
ghost text, editor behaviour identical to today. Enable only
explicitly (config or TOK_IDE_AI=1 via from_env).

Defaults are the measured seam defaults, unchanged: PSM format
(trained), cap16, no_repeat_ngram=4, cache_lam=0 greedy.
Round Q's L2R + cache lam=0.08 is available as the explicit
HostConfig.l2r_cache() profile -- ready, not the default;
flipping the default is Erin's call.

Host contract (all time injected, ms, so tests/hosts own the
clock):
  on_edit(text, cursor, now)  -> state; typing that matches the
      ghost head consumes it, anything else invalidates + arms
      debounce. Cursor moves / selection invalidate.
  poll(now)                   -> runs backend once debounce has
      elapsed (synchronous prototype; real host runs it off the
      UI thread and calls complete(token, result)).
  begin(now) / complete(tok, result) -> async seam: stale
      tokens (edit happened mid-flight) are discarded, never
      shown.
  accept()  -> (new_text, new_cursor) inserting the ghost, or
      None. dismiss() clears. Ghost is display-only until
      accept: the buffer is never mutated by a suggestion.
Backend: callable(prefix, suffix, config) -> str | dict(text=).
make_ide_fim_backend(bpe, logits_fn) adapts ide_fim
build_prompt + greedy_complete (+ cache hook iff lam>0).

Round V (local only): accept_partial(word|line), strict
settings JSON (load/save, env flag still wins), and Q2 pack
discovery (header-only TOKGPTQ2 check; explicit bad pack
raises, searched bad packs are skipped; resolve_host_config
keeps the feature OFF if enabled-but-no-pack). Still not
wired into either IDE; flag default off unchanged.
"""
import binascii, json, os, re, struct
from dataclasses import asdict, dataclass, replace

from ide_fim import build_prompt, greedy_complete, make_cache_hook

ENV_FLAG = "TOK_IDE_AI"
ENV_PACK = "TOK_IDE_AI_PACK"
PACK_MAGIC = b"TOKGPTQ2"
# discovery candidates per language, in order (searched dirs)
PACK_CANDIDATES = {
    "tok": ("weights_medium_cycle6.int8.bin", "tok_ai_mini.int8.bin"),
    "rust": ("weights_rust_phase1.int8.bin", "rust_ai_mini.int8.bin"),
}
_SPECIAL_TEXT = ("<fim_pre>", "<fim_suf>", "<fim_mid>", "\x00")


@dataclass(frozen=True)
class HostConfig:
    enabled: bool = False          # flag default OFF (round T)
    fmt: str = "psm"               # trained default; cap16 below
    max_new: int = 16
    no_repeat_ngram: int = 4
    cache_lam: float = 0.0         # greedy cache opt-in only
    debounce_ms: int = 250
    min_prefix_chars: int = 3
    max_ghost_chars: int = 512
    single_line: bool = False
    pack_path: str = None          # explicit Q2 pack, or None=discover

    def __post_init__(self):
        if self.fmt not in ("psm", "spm", "l2r"):
            raise ValueError(f"fmt {self.fmt!r}")
        if self.max_new < 1 or self.debounce_ms < 0:
            raise ValueError("max_new>=1, debounce_ms>=0 required")
        if not 0.0 <= self.cache_lam <= 1.0:
            raise ValueError(f"cache_lam {self.cache_lam} not in [0,1]")
        if self.min_prefix_chars < 0 or self.max_ghost_chars < 1:
            raise ValueError("bad char limits")
        if self.pack_path is not None and (
                not isinstance(self.pack_path, str)
                or not self.pack_path.strip()):
            raise ValueError("pack_path must be a non-empty path or None")

    @classmethod
    def l2r_cache(cls, **kw):
        """Round-Q profile: L2R + cache lam=0.08. Explicit only."""
        return cls(fmt="l2r", cache_lam=0.08, **kw)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Strict settings dict -> config. Unknown keys and
        wrong types refuse: a typo'd settings file must never
        silently enable or reconfigure the feature."""
        if not isinstance(data, dict):
            raise ValueError("settings must be a JSON object")
        fields = cls.__dataclass_fields__
        unknown = set(data) - set(fields)
        if unknown:
            raise ValueError(f"unknown settings keys {sorted(unknown)}")
        for k, v in data.items():
            want = fields[k].type
            if k == "pack_path":
                if v is not None and not isinstance(v, str):
                    raise ValueError("pack_path must be string/null")
            elif want is bool or want == "bool":
                if not isinstance(v, bool):
                    raise ValueError(f"{k} must be bool")
            elif want is int or want == "int":
                if not isinstance(v, int) or isinstance(v, bool):
                    raise ValueError(f"{k} must be int")
            elif want is float or want == "float":
                if not isinstance(v, (int, float)) \
                        or isinstance(v, bool):
                    raise ValueError(f"{k} must be number")
            elif want is str or want == "str":
                if not isinstance(v, str):
                    raise ValueError(f"{k} must be string")
        return cls(**data)

    @classmethod
    def from_env(cls, env=None, **kw):
        """TOK_IDE_AI=1/true/on enables; unset/0/off stays off;
        anything else refuses (a typo must not silently enable)."""
        env = os.environ if env is None else env
        raw = env.get(ENV_FLAG)
        if raw is None or raw.strip().lower() in ("", "0", "off",
                                                  "false", "no"):
            return cls(enabled=False, **kw)
        if raw.strip().lower() in ("1", "on", "true", "yes"):
            return cls(enabled=True, **kw)
        raise ValueError(f"{ENV_FLAG}={raw!r} not understood")


def load_settings(path, env=None):
    """Settings file (JSON) -> HostConfig. Missing file =
    defaults (flag OFF). Corrupt/invalid file raises -- the
    host surfaces it and stays off, never guesses. The env
    flag, when set, overrides the file's enabled bit only
    (TOK_IDE_AI=0 is a kill switch over a saved enable)."""
    if path is None or not os.path.exists(path):
        cfg = HostConfig()
    else:
        try:
            data = json.load(open(path))
        except (OSError, ValueError) as e:
            raise ValueError(f"settings {path}: {e}") from e
        try:
            cfg = HostConfig.from_dict(data)
        except ValueError as e:
            raise ValueError(f"settings {path}: {e}") from e
    env = os.environ if env is None else env
    if env.get(ENV_FLAG) is not None:
        cfg = replace(cfg, enabled=HostConfig.from_env(env).enabled)
    if env.get(ENV_PACK):
        cfg = replace(cfg, pack_path=env[ENV_PACK])
    return cfg


def save_settings(path, config):
    """Atomic settings write (tmp + replace). Explicit only;
    nothing calls this on import/startup."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(config.to_dict(), f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    return path


@dataclass(frozen=True)
class PackInfo:
    path: str
    source: str            # explicit | env | search
    size: int
    vocab: int
    d: int
    layers: int
    heads: int
    ctx: int
    mlp: int
    flags: int


def read_pack_header(path, source="search"):
    """Header-only TOKGPTQ2 validation (magic + sane cfg).
    Full CRC is verify_pack_crc(), separate so discovery at
    editor startup stays a 36-byte read."""
    with open(path, "rb") as f:
        head = f.read(36)
    if len(head) < 36 or head[:8] != PACK_MAGIC:
        raise ValueError(f"{path}: not a TOKGPTQ2 pack")
    vocab, d, layers, heads, ctx, mlp, flags = struct.unpack(
        "<7i", head[8:36])
    if not (0 < vocab <= 1_000_000 and 0 < d <= 8192
            and 0 < layers <= 64 and 0 < heads <= 128
            and 0 < ctx <= 65536 and 0 < mlp <= 32768
            and d % heads == 0):
        raise ValueError(f"{path}: implausible pack cfg "
                         f"vocab={vocab} d={d} L={layers} "
                         f"H={heads} ctx={ctx} mlp={mlp}")
    return PackInfo(path=str(path), source=source,
                    size=os.path.getsize(path), vocab=vocab, d=d,
                    layers=layers, heads=heads, ctx=ctx, mlp=mlp,
                    flags=flags)


def verify_pack_crc(path):
    """Full-file CRC32 trailer check (int8_pack format)."""
    raw = open(path, "rb").read()
    if len(raw) < 40 or raw[:8] != PACK_MAGIC:
        return False
    stored, = struct.unpack("<I", raw[-4:])
    return binascii.crc32(raw[:-4]) & 0xFFFFFFFF == stored


def discover_pack(config=None, env=None, search_dirs=None,
                  language="tok"):
    """Find a Q2 pack. Order: config.pack_path (explicit) >
    TOK_IDE_AI_PACK env > PACK_CANDIDATES[language] in each
    search dir (default: cwd). Explicit/env paths that are
    missing or invalid RAISE (a configured pack typo must
    surface, not silently fall back to another model);
    searched candidates that are missing/invalid are skipped.
    Returns PackInfo or None. Loads no weights."""
    if language not in PACK_CANDIDATES:
        raise ValueError(f"language {language!r} not tok|rust")
    env = os.environ if env is None else env
    if config is not None and config.pack_path:
        return read_pack_header(config.pack_path, source="explicit")
    if env.get(ENV_PACK):
        return read_pack_header(env[ENV_PACK], source="env")
    for folder in (search_dirs if search_dirs is not None else ["."]):
        for name in PACK_CANDIDATES[language]:
            cand = os.path.join(folder, name)
            if os.path.isfile(cand):
                try:
                    return read_pack_header(cand, source="search")
                except (OSError, ValueError):
                    continue
    return None


def resolve_host_config(settings_path=None, env=None,
                        search_dirs=None, language="tok"):
    """Startup glue -> (config, pack|None, status). Flag off:
    no discovery, no pack load, status says off. Enabled but
    no pack found: config returned DISABLED (feature stays
    off, editor identical) with the reason in status -- the
    host shows status on first enable so a missing pack is
    attributable, not mysterious (IDE_HOST.md)."""
    cfg = load_settings(settings_path, env=env)
    if not cfg.enabled:
        return cfg, None, "autocomplete off (TOK_IDE_AI unset/off)"
    pack = discover_pack(cfg, env=env, search_dirs=search_dirs,
                         language=language)
    if pack is None:
        return (replace(cfg, enabled=False), None,
                "autocomplete enabled but no Q2 pack found; "
                "staying off (set pack_path / TOK_IDE_AI_PACK)")
    return (cfg, pack,
            f"autocomplete on: {pack.path} fmt={cfg.fmt} "
            f"cap{cfg.max_new} vocab={pack.vocab} ctx={pack.ctx}")


def make_ide_fim_backend(bpe, logits_fn):
    """ide_fim Python backend -> host backend callable."""
    def backend(prefix, suffix, config):
        prompt = build_prompt(bpe, prefix, suffix, fmt=config.fmt,
                              max_new=config.max_new)
        hook = None
        if config.cache_lam > 0:
            hook = make_cache_hook(prompt["prefix_ids"],
                                   lam=config.cache_lam,
                                   suffix_ids=prompt["suffix_ids"])
        return greedy_complete(
            prompt, bpe, logits_fn, suffix_text=suffix,
            cache_hook=hook, single_line=config.single_line,
            no_repeat_ngram=config.no_repeat_ngram)
    return backend


class GhostSession:
    """One editor buffer's autocomplete state. See module doc."""

    def __init__(self, backend, config=None):
        self.backend = backend
        self.config = config or HostConfig()
        self.text = ""
        self.cursor = 0
        self.ghost = ""
        self._armed_at = None      # debounce deadline ms, or None
        self._gen = 0              # bumped on every invalidation
        self._pending = None       # (gen, prefix, suffix) in flight
        self.stats = dict(requests=0, shown=0, accepted=0,
                          partial_accepted=0, dismissed=0,
                          stale_discarded=0, suppressed=0,
                          backend_errors=0)

    @property
    def state(self):
        if not self.config.enabled:
            return "disabled"
        if self.ghost:
            return "ghost"
        if self._pending is not None:
            return "pending"
        if self._armed_at is not None:
            return "debouncing"
        return "idle"

    def set_enabled(self, enabled):
        self.config = replace(self.config, enabled=bool(enabled))
        if not enabled:
            self.ghost = ""
            self._armed_at = None
            self._pending = None
            self._gen += 1
        return self.state

    def _invalidate(self):
        self.ghost = ""
        self._pending = None
        self._gen += 1

    def on_edit(self, text, cursor, now_ms):
        """Buffer/cursor changed (typing, paste, move, undo)."""
        if not 0 <= cursor <= len(text):
            raise ValueError(f"cursor {cursor} outside buffer")
        # typing the ghost head consumes it without a new request
        if (self.ghost and cursor == self.cursor + 1
                and text[:cursor] == self.text[:self.cursor]
                + self.ghost[0]
                and text[cursor:] == self.text[self.cursor:]):
            self.ghost = self.ghost[1:]
            self.text, self.cursor = text, cursor
            if not self.ghost:
                self._armed_at = now_ms + self.config.debounce_ms
            return self.state
        changed = (text != self.text or cursor != self.cursor)
        self.text, self.cursor = text, cursor
        if changed:
            self._invalidate()
            self._armed_at = (now_ms + self.config.debounce_ms
                              if self.config.enabled else None)
        return self.state

    def begin(self, now_ms):
        """Start a request if due. Returns (token, prefix, suffix)
        for the host to run async, or None. Token is opaque;
        pass it back to complete()."""
        if not self.config.enabled or self.ghost:
            return None
        if self._armed_at is None or now_ms < self._armed_at:
            return None
        if self.cursor < self.config.min_prefix_chars:
            self._armed_at = None
            return None
        prefix = self.text[:self.cursor]
        suffix = self.text[self.cursor:]
        if not prefix.strip():
            self._armed_at = None
            return None
        self._armed_at = None
        self._pending = (self._gen, prefix, suffix)
        self.stats["requests"] += 1
        return self._gen, prefix, suffix

    def complete(self, token, result):
        """Deliver a backend result; stale results never show."""
        if self._pending is None or token != self._pending[0] \
                or token != self._gen or not self.config.enabled:
            self.stats["stale_discarded"] += 1
            return self.state
        self._pending = None
        text = result.get("text", "") if isinstance(result, dict) \
            else str(result or "")
        if (not text.strip() or len(text) > self.config.max_ghost_chars
                or any(s in text for s in _SPECIAL_TEXT)):
            self.stats["suppressed"] += 1
            return self.state
        self.ghost = text
        self.stats["shown"] += 1
        return self.state

    def poll(self, now_ms):
        """Synchronous prototype driver: begin + run + complete.
        Backend errors suppress the ghost, never raise into the
        editor (counted in stats; host logs them)."""
        started = self.begin(now_ms)
        if started is None:
            return self.state
        token, prefix, suffix = started
        try:
            result = self.backend(prefix, suffix, self.config)
        except Exception:
            self.stats["backend_errors"] += 1
            self._pending = None
            return self.state
        return self.complete(token, result)

    def accept(self):
        """Insert ghost at cursor -> (text, cursor) or None.
        Whole-ghost accept only in the prototype; word/line
        partial accept is a host UX decision (IDE_HOST.md)."""
        if not self.ghost or not self.config.enabled:
            return None
        ghost, self.ghost = self.ghost, ""
        self.text = (self.text[:self.cursor] + ghost
                     + self.text[self.cursor:])
        self.cursor += len(ghost)
        self._gen += 1
        self.stats["accepted"] += 1
        return self.text, self.cursor

    def accept_partial(self, unit="word"):
        """Accept the head of the ghost, keep the rest showing.
        unit="word": leading spaces/tabs + one word-char run,
        or a single punctuation char; a leading newline is
        taken with its indent. unit="line": through the first
        newline inclusive (whole ghost if none).
        -> (text, cursor, remaining_ghost) or None. Buffer is
        mutated only by the accepted head, same as accept()."""
        if not self.ghost or not self.config.enabled:
            return None
        if unit == "line":
            nl = self.ghost.find("\n")
            take = self.ghost if nl < 0 else self.ghost[:nl + 1]
        elif unit == "word":
            g = self.ghost
            if g.startswith("\n"):
                m = re.match(r"\n[ \t]*", g)
            else:
                m = re.match(r"[ \t]*(?:[A-Za-z0-9_]+|\S)", g)
                if m is None:      # ghost is only spaces/tabs
                    m = re.match(r"[ \t]+", g)
            take = m.group(0)
        else:
            raise ValueError(f"unit {unit!r} not word|line")
        if not take:
            return None
        self.ghost = self.ghost[len(take):]
        self.text = (self.text[:self.cursor] + take
                     + self.text[self.cursor:])
        self.cursor += len(take)
        self._gen += 1
        self.stats["partial_accepted"] += 1
        if not self.ghost:
            self.stats["accepted"] += 1
        return self.text, self.cursor, self.ghost

    def dismiss(self):
        if self.ghost:
            self.stats["dismissed"] += 1
        self._invalidate()
        self._armed_at = None
        return self.state
