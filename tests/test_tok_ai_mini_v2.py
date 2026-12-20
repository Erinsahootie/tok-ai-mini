import subprocess, numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from model2 import load2, forward
from bpe import BPE, train_bpe

def test_bpe_roundtrip():
    bpe = BPE.load('bpe512.json')
    s = "<python>\ndef add(a, b):\n    return a + b  # comment\n"
    assert bpe.decode(bpe.encode(s)) == s
    assert bpe.vocab == 512
    print('bpe roundtrip PASS', len(bpe.encode(s)), 'tokens for', len(s), 'chars')

def test_logits_match_v2():
    p, cfg, bpe = load2('weights2.bin')
    prompt = '<python>\ndef add(a, b):\n    return '
    ids = np.array([bpe.encode(prompt)])
    ref = forward(p, cfg, ids)[0][0, -1]
    out = subprocess.check_output(['./tok_ai_mini_v2.elf', '--logits', 'weights2.bin', prompt], text=True)
    tok = np.array([float(x) for x in out.split()])
    assert len(tok) == len(ref), (len(tok), len(ref))
    assert np.abs(tok - ref).max() < 1e-3, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()
    print('v2 logits match PASS maxdiff', np.abs(tok - ref).max())

def test_generation_deterministic_v2():
    a = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights2.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    b = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights2.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    assert a == b and a.startswith('<tok>\nfn ')
    print('v2 deterministic PASS')

def test_logits_match_v3():
    # v3 = v2 config/recipe + synthetic Tok corpus (train3.py)
    p, cfg, bpe = load2('weights3.bin')
    prompt = '<tok>\nfn fib(n:i64) -> i64 {\n  '
    ids = np.array([bpe.encode(prompt)])
    ref = forward(p, cfg, ids)[0][0, -1]
    out = subprocess.check_output(['./tok_ai_mini_v2.elf', '--logits', 'weights3.bin', prompt], text=True)
    tok = np.array([float(x) for x in out.split()])
    assert len(tok) == len(ref), (len(tok), len(ref))
    assert np.abs(tok - ref).max() < 1e-3, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()
    a = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights3.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    b = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights3.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    assert a == b and a.startswith('<tok>\nfn ')
    print('v3 logits match + deterministic PASS maxdiff', np.abs(tok - ref).max())

def test_logits_match_v4():
    # v4 = v3 recipe + Gemini Tok corpus low-weight subsample (train4.py)
    p, cfg, bpe = load2('weights4.bin')
    prompt = '<tok>\nfn main() !io {\n  '
    ids = np.array([bpe.encode(prompt)])
    ref = forward(p, cfg, ids)[0][0, -1]
    out = subprocess.check_output(['./tok_ai_mini_v2.elf', '--logits', 'weights4.bin', prompt], text=True)
    tok = np.array([float(x) for x in out.split()])
    assert len(tok) == len(ref), (len(tok), len(ref))
    assert np.abs(tok - ref).max() < 1e-3, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()
    a = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights4.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    b = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights4.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    assert a == b and a.startswith('<tok>\nfn ')
    print('v4 logits match + deterministic PASS maxdiff', np.abs(tok - ref).max())

def test_logits_match_v5():
    # v5 = v3 recipe + Dr Useful Tok corpus full weight x3 (train5.py)
    p, cfg, bpe = load2('weights5.bin')
    prompt = '<tok>\nfn main() !io {\n  '
    ids = np.array([bpe.encode(prompt)])
    ref = forward(p, cfg, ids)[0][0, -1]
    out = subprocess.check_output(['./tok_ai_mini_v2.elf', '--logits', 'weights5.bin', prompt], text=True)
    tok = np.array([float(x) for x in out.split()])
    assert len(tok) == len(ref), (len(tok), len(ref))
    assert np.abs(tok - ref).max() < 1e-3, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()
    a = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights5.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    b = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights5.bin', '<tok>\nfn ', '40', '0.8', '7'], text=True)
    assert a == b and a.startswith('<tok>\nfn ')
    print('v5 logits match + deterministic PASS maxdiff', np.abs(tok - ref).max())

def test_logits_match_v6():
    # v6 = weights5 + HF streaming increment (stream_train.py)
    p, cfg, bpe = load2('weights6.bin')
    prompt = '<python>\ndef add(a, b):\n    return '
    ids = np.array([bpe.encode(prompt)])
    ref = forward(p, cfg, ids)[0][0, -1]
    out = subprocess.check_output(['./tok_ai_mini_v2.elf', '--logits', 'weights6.bin', prompt], text=True)
    tok = np.array([float(x) for x in out.split()])
    assert len(tok) == len(ref) and np.abs(tok - ref).max() < 1e-3
    assert tok.argmax() == ref.argmax()
    print('v6 logits match PASS maxdiff', np.abs(tok - ref).max())

def test_v1_still_loads():
    out = subprocess.check_output(['./tok_ai_mini_v2.elf', 'weights.bin', 'Tok is ', '30', '0.8', '7'], text=True)
    assert out.startswith('Tok is ')
    print('v1 compat PASS')

if __name__ == '__main__':
    test_bpe_roundtrip(); test_logits_match_v2()
    test_generation_deterministic_v2(); test_logits_match_v3(); test_logits_match_v4(); test_logits_match_v5(); test_logits_match_v6(); test_v1_still_loads()
