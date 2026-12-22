"""Round T: IDE host prototype -- flag default off, ghost
state machine, stale discard, ide_fim backend adapter (stub
logits). No IDE wired, no training, nothing pushed."""
import json, os, struct, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_host import (GhostSession, HostConfig, discover_pack,
                      load_settings, make_ide_fim_backend,
                      read_pack_header, resolve_host_config,
                      save_settings, verify_pack_crc)
from ide_fim import load_fim_bpe


def _session(enabled=True, result="x + 1", **kw):
    calls = []

    def backend(prefix, suffix, config):
        calls.append((prefix, suffix, config))
        if isinstance(result, Exception):
            raise result
        return result

    cfg = HostConfig(enabled=enabled, debounce_ms=100, **kw)
    return GhostSession(backend, cfg), calls


def _type(s, text="let y = ", now=0):
    s.on_edit(text, len(text), now)
    return s


def test_flag_default_off_backend_never_called():
    assert HostConfig().enabled is False
    assert HostConfig.from_env({}).enabled is False
    assert HostConfig.from_env({"TOK_IDE_AI": "0"}).enabled is False
    assert HostConfig.from_env({"TOK_IDE_AI": "1"}).enabled is True
    try:
        HostConfig.from_env({"TOK_IDE_AI": "maybe"})
        raise AssertionError("typo flag accepted")
    except ValueError:
        pass
    s, calls = _session(enabled=False)
    _type(s)
    assert s.state == "disabled"
    assert s.poll(10_000) == "disabled"
    assert calls == [] and s.ghost == "" and s.accept() is None


def test_defaults_psm_cap16_and_l2r_cache_profile():
    c = HostConfig(enabled=True)
    assert (c.fmt, c.max_new, c.no_repeat_ngram,
            c.cache_lam) == ("psm", 16, 4, 0.0)
    q = HostConfig.l2r_cache(enabled=True)
    assert (q.fmt, q.cache_lam, q.max_new) == ("l2r", 0.08, 16)
    for bad in [dict(fmt="xyz"), dict(cache_lam=2.0),
                dict(max_new=0)]:
        try:
            HostConfig(**bad)
            raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass


def test_debounce_ghost_accept_dismiss():
    s, calls = _session()
    _type(s, now=0)
    assert s.poll(50) == "debouncing" and calls == []
    assert s.poll(100) == "ghost" and len(calls) == 1
    assert calls[0][0] == "let y = " and calls[0][1] == ""
    assert s.text == "let y = "          # buffer unmutated
    assert s.accept() == ("let y = x + 1", len("let y = x + 1"))
    assert s.stats["accepted"] == 1
    _type(s, "let z = ", now=200)
    assert s.poll(300) == "ghost"
    assert s.dismiss() == "idle" and s.ghost == ""
    assert s.poll(10_000) == "idle"      # dismissed stays gone


def test_typing_consumes_ghost_head():
    s, calls = _session(result="abc")
    _type(s, now=0)
    assert s.poll(100) == "ghost"
    s.on_edit("let y = a", 9, 110)
    assert s.ghost == "bc" and s.state == "ghost"
    s.on_edit("let y = ax", 10, 120)     # mismatch invalidates
    assert s.ghost == "" and s.state == "debouncing"
    assert len(calls) == 1               # no extra request yet


def test_stale_result_discarded():
    s, _ = _session()
    _type(s, now=0)
    token, prefix, suffix = s.begin(100)
    s.on_edit("let y = 9", 9, 110)       # edit mid-flight
    assert s.complete(token, "stale") != "ghost"
    assert s.ghost == "" and s.stats["stale_discarded"] == 1
    # disabling mid-flight also discards
    s2, _ = _session()
    _type(s2, now=0)
    token, _, _ = s2.begin(100)
    s2.set_enabled(False)
    s2.complete(token, "x")
    assert s2.ghost == "" and s2.state == "disabled"


def test_suppression_and_backend_error():
    for result in ["", "   ", "<fim_mid>leak", "x" * 600]:
        s, _ = _session(result=result)
        _type(s, now=0)
        assert s.poll(100) == "idle", result[:20]
        assert s.stats["suppressed"] == 1
    s, _ = _session(result=RuntimeError("pack missing"))
    _type(s, now=0)
    assert s.poll(100) == "idle"         # never raises into editor
    assert s.stats["backend_errors"] == 1


def test_min_prefix_and_cursor_guards():
    s, calls = _session()
    s.on_edit("ab", 2, 0)
    assert s.poll(1000) == "idle" and calls == []
    try:
        s.on_edit("abc", 9, 0)
        raise AssertionError("bad cursor accepted")
    except ValueError:
        pass


def test_ide_fim_backend_adapter_stub_logits():
    bpe = load_fim_bpe("bpe_tok768_stripped.json")
    want = bpe.encode("total")[0]

    def logits_fn(ids):
        lg = np.full(771, -10.0)
        lg[want] = 10.0
        return lg

    backend = make_ide_fim_backend(bpe, logits_fn)
    s = GhostSession(backend, HostConfig(enabled=True,
                                         debounce_ms=0, max_new=4))
    s.on_edit("fn f() !io {\n  ret ", 19, 0)
    # suffix present: PSM prompt path through build_prompt
    s.text, s.cursor = "fn f() !io {\n  ret \n}\n", 19
    s.on_edit(s.text, s.cursor, 0)
    assert s.poll(0) in ("ghost", "idle")
    if s.ghost:
        assert "<fim" not in s.ghost
    # L2R+cache profile also runs through the adapter
    s2 = GhostSession(backend, HostConfig.l2r_cache(
        enabled=True, debounce_ms=0, max_new=4))
    s2.on_edit("fn f() !io {\n  ret ", 19, 0)
    assert s2.poll(0) in ("ghost", "idle")


def _ghost(result):
    s, _calls = _session(result=result)
    _type(s, now=0)
    assert s.poll(100) == "ghost"
    return s


def test_partial_accept_word_and_line():
    s = _ghost("total + tax\nreturn total")
    assert s.accept_partial("word") == (
        "let y = total", 13, " + tax\nreturn total")
    assert s.state == "ghost"
    assert s.accept_partial("word")[2] == " tax\nreturn total"
    assert s.accept_partial("line") == (
        "let y = total + tax\n", 20, "return total")
    assert s.stats["partial_accepted"] == 3
    assert s.accept() == ("let y = total + tax\nreturn total", 32)
    # newline-led ghost: word takes newline + indent
    s = _ghost("\n    ret x")
    assert s.accept_partial("word") == ("let y = \n    ", 13, "ret x")
    # punctuation single char; draining counts as accepted
    s = _ghost(");")
    assert s.accept_partial("word")[2] == ";"
    text, cur, rest = s.accept_partial("word")
    assert rest == "" and s.stats["accepted"] == 1
    assert s.accept_partial("word") is None
    try:
        _ghost("x").accept_partial("char")
        raise AssertionError("bad unit accepted")
    except ValueError:
        pass


def test_settings_roundtrip_strict_and_env_wins():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "ide_ai.json")
        assert load_settings(path, env={}).enabled is False  # missing=off
        cfg = HostConfig.l2r_cache(enabled=True,
                                   pack_path="/packs/tok.int8.bin")
        save_settings(path, cfg)
        got = load_settings(path, env={})
        assert got == cfg and got.fmt == "l2r" and got.cache_lam == 0.08
        # env kill switch beats saved enable; env pack beats file
        assert load_settings(path, env={"TOK_IDE_AI": "0"}).enabled is False
        assert load_settings(path, env={
            "TOK_IDE_AI_PACK": "/other.int8.bin"}).pack_path == "/other.int8.bin"
        for bad in [{"enabled": "yes"}, {"nope": 1}, {"max_new": True},
                    {"fmt": "xyz"}, ["not", "object"]]:
            json.dump(bad, open(path, "w"))
            try:
                load_settings(path, env={})
                raise AssertionError(f"{bad} accepted")
            except ValueError:
                pass
        open(path, "w").write("{corrupt")
        try:
            load_settings(path, env={})
            raise AssertionError("corrupt settings accepted")
        except ValueError:
            pass


def _fake_pack(path, vocab=771, d=224, layers=2, heads=7, ctx=256,
               mlp=496, flags=3, magic=b"TOKGPTQ2"):
    import binascii
    buf = magic + struct.pack("<7i", vocab, d, layers, heads, ctx,
                              mlp, flags) + b"\x00" * 64
    buf += struct.pack("<I", binascii.crc32(buf) & 0xFFFFFFFF)
    open(path, "wb").write(buf)
    return path


def test_pack_discovery_and_resolve():
    with tempfile.TemporaryDirectory() as d:
        # enabled, nothing found -> stays off with reason
        cfg, pack, status = resolve_host_config(
            None, env={"TOK_IDE_AI": "1"}, search_dirs=[d])
        assert cfg.enabled is False and pack is None
        assert "no Q2 pack" in status
        # off -> no discovery even if a pack sits there
        _fake_pack(os.path.join(d, "weights_medium_cycle6.int8.bin"))
        cfg, pack, status = resolve_host_config(
            None, env={}, search_dirs=[d])
        assert cfg.enabled is False and pack is None and "off" in status
        # enabled + searched pack -> on, header parsed, crc ok
        cfg, pack, status = resolve_host_config(
            None, env={"TOK_IDE_AI": "1"}, search_dirs=[d])
        assert cfg.enabled and pack.source == "search"
        assert (pack.vocab, pack.d, pack.ctx) == (771, 224, 256)
        assert "cap16" in status and verify_pack_crc(pack.path)
        # rust candidates are a different namespace
        assert discover_pack(env={}, search_dirs=[d],
                             language="rust") is None
        # invalid searched candidate skipped, next candidate used
        _fake_pack(os.path.join(d, "weights_medium_cycle6.int8.bin"),
                   magic=b"NOPE0000")
        _fake_pack(os.path.join(d, "tok_ai_mini.int8.bin"))
        pack = discover_pack(env={}, search_dirs=[d])
        assert pack.path.endswith("tok_ai_mini.int8.bin")
        # explicit/env bad pack raises (no silent fallback)
        for kw in [dict(config=HostConfig(pack_path="/nope.int8.bin")),
                   dict(env={"TOK_IDE_AI_PACK": "/nope.int8.bin"})]:
            try:
                discover_pack(search_dirs=[d], **kw)
                raise AssertionError(f"{kw} accepted")
            except (OSError, ValueError):
                pass
        # implausible cfg refused at header read
        bad = _fake_pack(os.path.join(d, "bad.int8.bin"), heads=6)
        try:
            read_pack_header(bad)
            raise AssertionError("d%heads!=0 accepted")
        except ValueError:
            pass
        assert verify_pack_crc(bad) is True   # crc fine, cfg is not


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
