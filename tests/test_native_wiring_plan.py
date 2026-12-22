"""Round Y/AE/AF: IDE_NATIVE_WIRING.md facts vs ide.tok.
Fails loudly if load-bearing claims drift (conditional ghost
bindings flag-off stub, wakeup loop, NoExpose idle fix,
config/subprocess patterns)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
IDE = os.path.normpath(os.path.join(
    ROOT, "..", "tok-native-ide", "ide.tok"))
ELF = os.path.join(ROOT, "tok_ai_mini_q2.tok")
DOC = os.path.join(ROOT, "IDE_NATIVE_WIRING.md")


def _read(path):
    return open(path).read() if os.path.isfile(path) else None


def test_plan_doc_defaults_off():
    doc = _read(DOC)
    assert doc is not None
    assert "default-off" in doc and "PSM, cap16" in doc
    assert "no default-on" in doc


def test_ide_facts_still_hold():
    src = _read(IDE)
    if src is None:
        return  # sibling checkout absent on this box
    lines = src.splitlines()
    assert 5000 < len(lines) < 5400, len(lines)
    # slice 3 (round AE): conditional ghost keys only while
    # visible; no-ghost Tab/Esc/Ctrl+Right unchanged
    assert "if ghost_visible() {" in src
    assert "ghost_accept()" in src and "ghost_dismiss()" in src
    assert "ghost_accept_partial_word()" in src
    assert "indent_selection(false)" in src      # Tab fallback
    assert "word_jump(1, shift)" in src          # Ctrl+Right fallback
    # round AF idle fix: no NoExpose redraw loop
    assert "XSetGraphicsExposures(dpy, gc, 0)" in src
    assert "fn event_marks_redraw(" in src
    assert "redraw-noexpose-never" in src
    # slice 2 (round AC): clock/sleep externs + deadline wakeup
    # landed, feature still absent; poll route not taken
    assert "XNextEvent(dpy, ev)" in src
    for present in ("extern fn clock_gettime(", "extern fn usleep(",
                    "wake_deadline_ms := 0 - 1",
                    "fn wake_wait_ms(", "fn wake_poll()",
                    "wake-default-disarmed"):
        assert present in src, present
    for absent in ("extern fn poll(", "XConnectionNumber"):
        assert absent not in src, absent
    # reuse patterns exist
    for present in ("fn load_ai_config()", "fn ai_send()",
                    "fn insert_str(", "fn edit_replace(",
                    "fn draw()", "fn selftest()",
                    "extern fn system(", "extern fn getenv(",
                    "/.config/tok-ide/ai.conf"):
        assert present in src, present
    # ghost wired stubbed, flag default OFF (round AE)
    assert "ghost_enabled := false" in src
    assert "TOK_IDE_AI" in src
    assert "/.config/tok-ide/ghost.conf" in src
    assert "fn ghost_begin(" in src and "fn ghost_complete(" in src
    assert "ghost-default-off" in src


def test_elf_fim_mode_slice1_done_ide_unwired():
    # round AA slice 1, AC slice 2, AE slice 3 (ghost stub),
    # AF idle NoExpose fix; slices 4-5 not started
    src = _read(ELF)
    assert src is not None
    assert "--greedy-ids" in src and "fn bpe_encode(" in src
    assert "--greedy-fim" in src and "fn build_fim_ids(" in src
    plan = _read(os.path.join(ROOT, "IDE_NATIVE_WIRING.md"))
    assert "DONE round AA" in plan
    assert "DONE round AC" in plan
    assert "DONE round AE" in plan
    assert "Resolved" in plan and "round AF" in plan
    assert "default-off" in plan


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
