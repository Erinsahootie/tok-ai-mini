import subprocess, numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from model import load, forward

def test_logits_match():
    p, cfg, vocab = load('weights.bin')
    stoi = {c: i for i, c in enumerate(vocab)}
    prompt = '<tok>\nfn '
    ids = np.array([[stoi[ord(c)] for c in prompt]])
    ref = forward(p, cfg, ids)[0][0, -1]
    out = subprocess.check_output(['./tok_ai_mini.elf', '--logits', 'weights.bin', prompt], text=True)
    tok = np.array([float(x) for x in out.split()])
    assert len(tok) == len(ref), (len(tok), len(ref))
    assert np.abs(tok - ref).max() < 1e-4, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()

def test_generation_deterministic():
    a = subprocess.check_output(['./tok_ai_mini.elf', 'weights.bin', 'Tok is ', '60', '0.8', '7'], text=True)
    b = subprocess.check_output(['./tok_ai_mini.elf', 'weights.bin', 'Tok is ', '60', '0.8', '7'], text=True)
    assert a == b and a.startswith('Tok is ') and len(a) > 60

def test_greedy_runs():
    out = subprocess.check_output(['./tok_ai_mini.elf', 'weights.bin', 'fn main', '40', '0.1', '3'], text=True)
    assert out.startswith('fn main')

if __name__ == '__main__':
    test_logits_match(); print('logits match PASS')
    test_generation_deterministic(); print('deterministic generation PASS')
    test_greedy_runs(); print('greedy PASS')
