"""Audit saved catalogue responses; this does not rerun a live sky search."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'catalogues'
TARGETS = {
    '766204400015360': (289.482269, 44.299900, '2126922956661040384', 3),
    '658204100013603': (75.213593, 30.607485, '156780707331691904', 2),
}


def main():
    scope = pd.read_csv(DATA / 'scope_matches.csv', dtype={'target_oid': str, 'Gaia_EDR3___id': str})
    report = []
    for oid, (ra, dec, gaia, count) in TARGETS.items():
        rows = scope[scope.target_oid == oid]
        assert len(rows) == count, (oid, len(rows))
        assert set(rows.Gaia_EDR3___id) == {gaia}, oid
        separation = SkyCoord(ra * u.deg, dec * u.deg).separation(SkyCoord(rows.ra.to_numpy() * u.deg, rows.dec.to_numpy() * u.deg)).arcsec
        assert np.all(separation < 0.1), (oid, separation)
        report.append(f'{oid}: {len(rows)} SCoPe records, matching Gaia IDs; maximum separation {max(separation):.4f} arcsec.')

    queries = json.loads((DATA / 'catalogue_queries.json').read_text())
    ns = {'v': 'http://www.ivoa.net/xml/VOTable/v1.3'}
    checked = 0
    for oid in TARGETS:
        root = ET.parse(DATA / f'{oid}_vizier.xml').getroot()
        assert not [el for el in root.findall('.//v:INFO', ns) if el.get('name') == 'QUERY_STATUS' and el.get('value') in ('ERROR', 'OVERFLOW')], oid
        tables = {el.get('name'): el for el in root.findall('.//v:TABLE', ns)}
        for query in (q for q in queries if q['oid'] == oid):
            assert query['status'] == 'completed', query
            name = query['catalogue_table']
            assert name in tables, (oid, name, list(tables))
            count = len(tables[name].findall('.//v:TR', ns))
            assert count == query['rows'], (oid, name, count)
            checked += 1
    report.append(f'{checked} targeted VizieR table responses match their recorded row counts.')
    report.append('These are checks of bundled excerpts and responses. Full catalogue searches, including the unresolved Ofek comparison, are not reproduced here.')
    out = ROOT / 'output'
    out.mkdir(exist_ok=True)
    (out / 'catalogue_check.txt').write_text('\n'.join(report) + '\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
