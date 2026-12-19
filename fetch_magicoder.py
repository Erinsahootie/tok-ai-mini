"""Stream a sample of ise-uiuc/Magicoder-OSS-Instruct-75K (MIT, not gated).
Uses HF datasets-server rows API (streaming equivalent, no bulk download).
Writes magicoder_sample.txt as <instruction>/<response> pairs.
Full dataset on a box: load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", streaming=True)
"""
import urllib.request, json, sys, random

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rows = []
    rng = random.Random(3)
    while len(rows) < n:
        off = rng.randrange(0, 70000)
        url = (f"https://datasets-server.huggingface.co/rows?dataset="
               f"ise-uiuc%2FMagicoder-OSS-Instruct-75K&config=default&split=train"
               f"&offset={off}&length=100")
        d = json.load(urllib.request.urlopen(url, timeout=30))
        rows += [r['row'] for r in d['rows']]
    rows = rows[:n]
    out, langs = [], {}
    for r in rows:
        langs[r['lang']] = langs.get(r['lang'], 0) + 1
        prob = r['problem'][:600].strip()
        sol = r['solution'][:900].strip()
        out.append(f"<instruction>\n{prob}\n<response>\n{sol}\n")
    text = ''.join(out)
    open('magicoder_sample.txt', 'w').write(text)
    print('rows', len(rows), 'chars', len(text), 'langs', langs)

if __name__ == '__main__':
    main()
