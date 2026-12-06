"""Compare regenerated measurements with the immutable reference outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
checks = 0


def compare_values(expected, actual, label):
    global checks
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), label
        for key in expected:
            compare_values(expected[key], actual[key], f'{label}/{key}')
    elif isinstance(expected, list):
        assert len(expected) == len(actual), label
        for i, (x, y) in enumerate(zip(expected, actual)):
            compare_values(x, y, f'{label}/{i}')
    elif isinstance(expected, bool) or isinstance(expected, int):
        assert expected == actual, (label, expected, actual)
        checks += 1
    elif isinstance(expected, float):
        assert np.isclose(expected, actual, rtol=2e-6, atol=2e-8, equal_nan=True), (label, expected, actual)
        checks += 1
    else:
        assert expected == actual, (label, expected, actual)
        checks += 1


def main():
    global checks
    files = 0
    for part in ('results', 'figure_data'):
        reference = ROOT / 'reference' / part
        generated = ROOT / 'output' / part
        for old in sorted(reference.iterdir()):
            if old.suffix not in ('.json', '.csv', '.npz'):
                continue
            new = generated / old.name
            assert new.is_file(), f'Missing regenerated file: {new}'
            if old.suffix == '.json':
                compare_values(json.loads(old.read_text()), json.loads(new.read_text()), old.name)
            elif old.suffix == '.csv':
                a, b = pd.read_csv(old), pd.read_csv(new)
                assert list(a.columns) == list(b.columns) and a.shape == b.shape, old.name
                for column in a.columns:
                    if pd.api.types.is_numeric_dtype(a[column]):
                        assert np.allclose(a[column], b[column], rtol=2e-6, atol=2e-8, equal_nan=True), (old.name, column)
                    else:
                        assert a[column].equals(b[column]), (old.name, column)
                    checks += 1
            else:
                with np.load(old) as a, np.load(new) as b:
                    assert set(a.files) == set(b.files), old.name
                    for key in a.files:
                        assert a[key].shape == b[key].shape, (old.name, key)
                        assert np.allclose(a[key], b[key], rtol=2e-6, atol=2e-8, equal_nan=True), (old.name, key)
                        checks += 1
            files += 1
    message = f'Passed {checks} numerical/structural comparisons across {files} regenerated files.'
    (ROOT / 'output' / 'verification.txt').write_text(message + '\nFloating-point tolerance: rtol=2e-6, atol=2e-8. Integer counts are exact.\n')
    print(message)


if __name__ == '__main__':
    main()
