"""Int8 per-tensor quantization: weights.bin -> weights_int8.bin (~4x smaller).
Tok loader dequantizes at load; compute stays f64. Quality delta measured here."""
import numpy as np, struct
from model import load, order, forward

def main():
    p, cfg, vocab = load('weights.bin')
    with open('weights_int8.bin', 'wb') as f:
        f.write(b'TOKGPTQ1')
        f.write(struct.pack('<6i', cfg['vocab'], cfg['d'], cfg['layers'], cfg['heads'], cfg['ctx'], cfg['mlp']))
        f.write(bytes(vocab))
        scales = []
        for k in order(cfg):
            scales.append(float(np.abs(p[k]).max() / 127.0) or 1.0)
        f.write(np.array(scales, dtype='<f4').tobytes())
        for k, sc in zip(order(cfg), scales):
            q = np.clip(np.round(p[k] / sc), -127, 127).astype(np.int8)
            f.write(q.tobytes())
    # quality: dequantized logits vs f32 on a few prompts
    pq = {k: np.clip(np.round(p[k] / (np.abs(p[k]).max() / 127.0)), -127, 127) * (np.abs(p[k]).max() / 127.0)
          for k in p}
    stoi = {c: i for i, c in enumerate(vocab)}
    for prompt in ['<tok>\nfn ', '<python>\ndef ', 'Tok is ']:
        ids = np.array([[stoi.get(ord(c), stoi[32]) for c in prompt]])
        a = forward(p, cfg, ids)[0][0, -1]; b = forward(pq, cfg, ids)[0][0, -1]
        print(prompt.strip(), 'logits maxdiff', float(np.abs(a - b).max()),
              'argmax same', bool(a.argmax() == b.argmax()))
    import os
    print('f32', os.path.getsize('weights.bin'), 'int8', os.path.getsize('weights_int8.bin'))

if __name__ == '__main__':
    main()
