"""v2.0.1: runs whose composites come from dailies never read MOD44C (ProductType noInput, NoMod44cInput)."""
import json
import logging
from pathlib import Path

import numpy as np
import pytest

import synthetic as syn
from test_YearRun import spec, _yr                       # noqa: F401  (fixture)

from modis_vcf.model import TileComposites
from modis_vcf.model.Metrics import Metrics
from modis_vcf.model.ProductType import NoMod44cInput
from modis_vcf.model.ProductTypeMod44 import ProductTypeMod44


def _noInput():
    return ProductTypeMod44(None, noInput=True)


def test_folder_still_required_for_mod44c():
    with pytest.raises(ValueError, match='VCF_MOD44_DIR'):
        ProductTypeMod44(None)


def test_no_input_has_calendar_and_never_reads():
    pt, ref = _noInput(), ProductTypeMod44(Path('.'))
    assert pt.inputDir is None
    assert (pt.yearOneDays, pt.yearTwoDays, pt.dayStep) == (ref.yearOneDays, ref.yearTwoDays, ref.dayStep)
    assert not issubclass(NoMod44cInput, RuntimeError)   # the MOD44C path turns RuntimeError into an empty day
    with pytest.raises(NoMod44cInput, match='h12v02'):
        pt.findFile('h12v02', 2019, 65, ProductTypeMod44.BAND1)


def test_missing_composite_stops_instead_of_empty_day(smallTile, tmp_path):
    mt = Metrics('h12v02', 2019, _noInput(), tmp_path, logging.getLogger('test'))
    with pytest.raises(NoMod44cInput):
        mt.getBandCube('Band_1')


def test_cached_composites_read_without_input(smallTile, tmp_path):
    syn.writeInputs(tmp_path / 'in', 'h12v02', 2019)
    ref = syn.metricsRoot(tmp_path / 'in', tmp_path / 'metrics')
    a, xa = ref.getBandCube('Band_1')
    # v2.0.3: a dailies run reads only a root recorded as built from dailies (composites.json); unrecorded, it is refused.
    with pytest.raises(RuntimeError, match='holds MOD44C composites or metrics'):
        Metrics('h12v02', 2019, _noInput(), tmp_path / 'metrics', logging.getLogger('test'))
    (tmp_path / 'metrics' / 'h12v02' / '2019' / TileComposites.SOURCE).write_text(json.dumps({'input': 'dailies'}))
    mt = Metrics('h12v02', 2019, _noInput(), tmp_path / 'metrics', logging.getLogger('test'))
    b, xb = mt.getBandCube('Band_1')
    assert xa == xb and np.array_equal(a, b)


def test_map_commands_pass_input(spec):                   # noqa: F811
    d, s = spec
    assert '--input' not in _yr(d, s)._commands('map:h12v02')[0]
    s['input'], s['dailiesDir'] = 'dailies', str(d)
    s.pop('cloudFallbackTree')
    c = _yr(d, s, 'spec2.json')._commands('map:h12v02')[0]
    assert c[c.index('--input') + 1] == 'dailies'


def test_split_commands_pass_input(spec):                 # noqa: F811
    """v2.0.2: the split of a dailies year never opens MOD44C (it needed VCF_MOD44_DIR before)."""
    d, s = spec
    assert '--input' not in _yr(d, s)._commands('split:tree')[0]
    s['input'], s['dailiesDir'] = 'dailies', str(d)
    s.pop('cloudFallbackTree')
    c = _yr(d, s, 'spec2.json')._commands('split:tree')[0]
    assert c[c.index('--input') + 1] == 'dailies'


def test_split_cli_dailies_needs_no_mod44_dir(monkeypatch, tmp_path):
    """trainingManifest build --input dailies hands TrainingManifest.build a no-input product type, with VCF_MOD44_DIR unset."""
    from modis_vcf.view import trainingManifest as tm
    seen = {}
    monkeypatch.setattr(tm.TrainingManifest, 'build', lambda *a, **k: seen.setdefault('pt', a[4]))
    (tmp_path / 'p.txt').write_text('CUnsMean13-Band_1')
    argv = ['build', '--manifest', str(tmp_path / 'm.parq'), '--predictors', str(tmp_path / 'p.txt'), '--root', str(tmp_path),
            '-y', '2019', '-o', str(tmp_path / 'out')]
    monkeypatch.setattr('sys.argv', ['trainingManifest.py'] + argv + ['--input', 'dailies'])
    assert tm.main() == 0
    assert seen['pt'].inputDir is None
    with pytest.raises(NoMod44cInput):
        seen['pt'].findFile('h12v02', 2019, 65, ProductTypeMod44.BAND1)
