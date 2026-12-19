"""Fetch a small permissive sample from The Stack v2 (bigcode/the-stack-v2).

Prereqs (Erin, one time):
 1. Hugging Face account, accept dataset terms on the dataset page
    ("Access repository" shares email/username with maintainers).
 2. HF token in env HF_TOKEN (Secure Vault route, never chat).
 3. AWS credentials for Software Heritage S3 content bucket in env
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY. Bulk download needs
    an agreement with Software Heritage/INRIA; this script caps at
    a few MB per language for personal training sample only.
Usage: python3 fetch_stack.py [mb_per_lang]  -> stack_corpus.txt + provenance.tsv
Then:  python3 train.py 1000 --init weights.bin --extra stack_corpus.txt --tag code
"""
import os, sys

LANGS = {'Python': 'python', 'JavaScript': 'js', 'Rust': 'rust', 'C': 'c',
         'Assembly': 'asm', 'HTML': 'html', 'CSS': 'css', 'Shell': 'sh',
         'SQL': 'sql', 'JSON': 'json', 'YAML': 'yaml', 'Markdown': 'md'}

def main():
    cap = int(float(sys.argv[1]) * 1e6) if len(sys.argv) > 1 else 2_000_000
    assert os.environ.get('HF_TOKEN'), 'HF_TOKEN not set (accept terms first, see docstring)'
    from datasets import load_dataset
    import boto3
    from smart_open import open as s3open
    s3 = boto3.Session().client('s3')
    out, prov = [], []
    for lang, tag in LANGS.items():
        ds = load_dataset('bigcode/the-stack-v2', lang, split='train', streaming=True)
        got = 0
        for row in ds:
            if got >= cap: break
            if row.get('license_type') != 'permissive': continue
            if row.get('is_vendor') or row.get('is_generated'): continue
            if not (200 < row.get('length_bytes', 0) < 20000): continue
            try:
                with s3open(f"s3://softwareheritage/content/{row['blob_id']}", 'rb',
                            compression='.gz', transport_params={'client': s3}) as f:
                    content = f.read().decode(row['src_encoding'], errors='ignore')
            except Exception as e:
                print(lang, 'skip', e); continue
            out.append(f'<{tag}>\n{content}\n'); got += len(content)
            prov.append(f"{tag}\t{row['repo_name']}\t{row['path']}\t{','.join(row['detected_licenses'] or [])}")
        print(lang, got, 'bytes')
    open('stack_corpus.txt', 'w').write(''.join(out))
    open('provenance.tsv', 'w').write('\n'.join(prov))
    print('wrote stack_corpus.txt + provenance.tsv (keep provenance: attribution)')

if __name__ == '__main__':
    main()
