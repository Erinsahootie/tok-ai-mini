"""Build balanced multi-language code corpus from our own repos.
Each chunk prefixed with a language tag: <tok> <python> <js> ...
Sources are Erin/Joel project repos in the sandbox (ours to train on).
SQL/JSON/YAML: small hand-written seed examples (labelled as such).
"""
import glob, os, random, json

W = os.path.expanduser('~/workspace')
def grab(patterns, cap):
    out, total = [], 0
    files = []
    for pat in patterns:
        files += [f for f in glob.glob(os.path.join(W, pat), recursive=True)
                  if '/target/' not in f and '/node_modules/' not in f and '/.git/' not in f]
    random.Random(1).shuffle(files)
    for f in files:
        if total >= cap: break
        try: t = open(f, encoding='utf-8', errors='ignore').read()
        except OSError: continue
        if len(t) < 80: continue
        out.append(t[:8000]); total += min(len(t), 8000)
    return out

SQL_SEED = """
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT);
INSERT INTO users (name, email) VALUES ('erin', 'erin@example.com');
SELECT id, name FROM users WHERE name LIKE 'e%' ORDER BY id LIMIT 10;
UPDATE users SET email = 'new@example.com' WHERE id = 1;
DELETE FROM users WHERE id = 2;
SELECT u.name, COUNT(o.id) AS orders FROM users u LEFT JOIN orders o ON o.user_id = u.id GROUP BY u.name HAVING COUNT(o.id) > 2;
CREATE INDEX idx_users_name ON users(name);
BEGIN TRANSACTION; INSERT INTO logs (msg) VALUES ('boot'); COMMIT;
SELECT * FROM posts WHERE created_at > '2026-01-01' ORDER BY created_at DESC;
ALTER TABLE users ADD COLUMN created_at TEXT DEFAULT CURRENT_TIMESTAMP;
"""
JSON_SEED = """
{"name": "tok-ai-mini", "version": "0.1.0", "params": 113480, "tags": ["tok", "ai"], "config": {"d": 64, "layers": 2, "heads": 4}}
{"user": {"id": 1, "name": "erin", "roles": ["admin", "builder"]}, "active": true}
[{"id": 1, "title": "hello"}, {"id": 2, "title": "world"}]
{"server": {"host": "localhost", "port": 8766}, "debug": false}
"""
YAML_SEED = """
name: tok-ai-mini
version: 0.1.0
build:
  target: x86_64
  steps:
    - compile
    - test
    - package
env:
  TOKC: ../tok-lang/tokc.py
on:
  push:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: bash build.sh
"""

LANGS = {
 'tok': (['tok-lang/**/*.tok', 'tok-js/*.tok', 'tok-ui/*.tok', 'gist-browser/*.tok', 'tok-tools/*.tok'], 90000),
 'python': (['tok-lang/*.py', 'tok-lang/tests/*.py', 'tok-tools/mcp/*.py', 'gistfall/*.py'], 70000),
 'js': (['infektedpc/pluto/crates/pluto-js/src/bindings/*.js'], 70000),
 'rust': (['infektedpc/pluto/crates/pluto-html/src/*.rs', 'infektedpc/pluto/crates/pluto-css/src/*.rs',
           'infektedpc/risky-riscv-emulator/crates/*/src/*.rs'], 70000),
 'c': (['gist-browser/*.c', 'tok-ui/hosts/*.c', 'tok-js/*.c'], 40000),
 'asm': (['tok-ai-model/asm_samples/*.s', 'tok-js/*.s'], 60000),
 'html': (['tok-ui/*.html', 'tok-web-ide/*.html'], 30000),
 'css': (['tok-ui/**/*.css'], 15000),
 'sh': (['tok-lang/*.sh', 'tok-ui/*.sh', 'tok-tools/*.sh', 'tok-js/*.sh'], 20000),
 'md': (['tok-lang/README.md', 'tok-lang/book/*.md'], 40000),
}

def build():
    chunks, stats = [], {}
    for lang, (pats, cap) in LANGS.items():
        parts = grab(pats, cap)
        stats[lang] = sum(len(p) for p in parts)
        for p in parts:
            chunks.append(f'<{lang}>\n' + p + '\n')
    # css: extract <style> blocks from our html pages
    import re
    css=''
    for f in glob.glob(os.path.join(W,'tok-ui/*.html'))+glob.glob(os.path.join(W,'your_files/gistfall/*.html')):
        css+='\n'.join(re.findall(r'<style>(.*?)</style>',open(f,errors='ignore').read(),re.S))
    if css:
        stats['css']=len(css)*3; chunks.append(('<css>\n'+css+'\n')*3)
    for lang, seed, reps in [('sql', SQL_SEED, 30), ('json', JSON_SEED, 60), ('yaml', YAML_SEED, 40)]:
        stats[lang] = len(seed) * reps
        chunks.append((f'<{lang}>\n' + seed + '\n') * reps)
    random.Random(2).shuffle(chunks)
    text = ''.join(chunks)
    text = ''.join(c if (32 <= ord(c) < 127 or c in '\n\t') else ' ' for c in text)
    text = text.replace('\t', '  ')
    return text, stats

if __name__ == '__main__':
    text, stats = build()
    print(json.dumps(stats, indent=1)); print('total chars', len(text))
    open('corpus.txt', 'w').write(text)
