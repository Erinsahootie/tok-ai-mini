import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from stream_train import (DATASETS, GATED_REFUSED, filter_reason,
                          format_row, norm_hash, render)


def test_format_and_filter():
    spec = DATASETS['magicoder']
    q, a, lang = format_row(spec, dict(
        problem='Write an add function',
        solution='def add(a, b):\n    """Return the sum."""\n    return a + b',
        lang='python'))
    assert lang == 'python' and filter_reason(q, a, lang) is None
    assert format_row(spec, dict(problem='', solution='x')) is None
    # secret-looking content is rejected
    assert filter_reason('write code please now',
                         'api_key = "supersecretvalue123"\nprint(1)',
                         'python') == 'secret'
    # non-programming language tag rejected
    assert filter_reason('write a function to sort a list please',
                         'def s(x):\n    return sorted(x)', 'klingon') == 'lang'
    # prose with no code hint rejected
    assert filter_reason('explain sorting to me in detail please',
                         'Sorting is arranging things in order from '
                         'smallest to largest for convenience', '') == 'nocode'
    print('format/filter PASS')


def test_dedup_hash_normalizes():
    a = norm_hash('Write  Add\n\ndef add(): pass')
    b = norm_hash('write add def add(): pass')
    assert a == b
    assert norm_hash('different') != a
    print('dedup hash PASS')


def test_render_shape():
    r = render('q' * 5000, 'a' * 9000)
    assert r.startswith('\x00<instruction>\n')
    assert '<response>' in r and len(r) < 6200  # truncated
    print('render PASS')


def test_gated_refused_and_licenses():
    assert 'stack-smol' in GATED_REFUSED and 'stack-v2' in GATED_REFUSED
    for name, spec in DATASETS.items():
        assert spec['license'] in ('MIT', 'Apache-2.0', 'CC-BY-4.0'), name
        assert spec['rows'] > 0
    print('licenses/gated PASS', {n: s['license'] for n, s in DATASETS.items()})


if __name__ == '__main__':
    test_format_and_filter(); test_dedup_hash_normalizes()
    test_render_shape(); test_gated_refused_and_licenses()
