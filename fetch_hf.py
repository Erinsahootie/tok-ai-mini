"""Stream samples from public HF datasets via datasets-server rows API.
Usage: fetch_hf.py codefeedback|stack-smol [rows]
Magicoder has its own fetch_magicoder.py. Order: Magicoder -> CodeFeedback -> Stack-smol.
"""
import urllib.request, urllib.parse, json, sys, random, time

def get(url):
    for a in range(3):
        try: return json.load(urllib.request.urlopen(url, timeout=30))
        except Exception as e:
            print('retry', e); time.sleep(3)
    raise RuntimeError(url)

def rows(dataset, n, maxoff):
    out, rng = [], random.Random(5)
    while len(out) < n:
        off = rng.randrange(0, maxoff)
        u = ("https://datasets-server.huggingface.co/rows?dataset=" +
             urllib.parse.quote(dataset, safe='') +
             f"&config=default&split=train&offset={off}&length=100")
        out += [r['row'] for r in get(u)['rows']]
    return out[:n]

def main():
    which, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if which == 'codefeedback':
        ds = 'm-a-p/CodeFeedback-Filtered-Instruction'
        info = get('https://huggingface.co/api/datasets/' + ds)
        print(ds, 'gated', info.get('gated'), [t for t in info['tags'] if 'license' in t or 'size' in t])
        rs = rows(ds, n, 140000)
        print('fields', list(rs[0].keys()))
        out = []
        for r in rs:
            q = (r.get('query') or r.get('instruction') or '')[:600].strip()
            a = (r.get('answer') or r.get('response') or r.get('output') or '')[:900].strip()
            if q and a: out.append(f"<instruction>\n{q}\n<response>\n{a}\n")
        open('codefeedback_sample.txt', 'w').write(''.join(out))
        print('pairs', len(out), 'chars', sum(len(x) for x in out))
    elif which == 'stack-smol':
        ds = 'bigcode/the-stack-smol'
        info = get('https://huggingface.co/api/datasets/' + ds)
        print(ds, 'gated', info.get('gated'), [t for t in info['tags'] if 'license' in t or 'size' in t or 'language' in t])
        print((info.get('description') or '')[:500])
        rs = rows(ds, n, 10000)
        print('fields', list(rs[0].keys()))
        out, langs = [], {}
        for r in rs:
            lang = (r.get('lang') or r.get('language') or 'code').lower()
            langs[lang] = langs.get(lang, 0) + 1
            content = (r.get('content') or '')[:4000]
            if content: out.append(f"<{lang}>\n{content}\n")
        open('stack_smol_sample.txt', 'w').write(''.join(out))
        print('files', len(out), 'chars', sum(len(x) for x in out), 'langs', langs)

if __name__ == '__main__':
    main()
