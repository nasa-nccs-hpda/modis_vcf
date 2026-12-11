"""v2.0.3 guards (review of PR #16): a metrics root is never reused across inputs or keys files, a cleaned root is not reported
as built, keys-mode composites never make a map, and the product is checked before anything is written."""
import json
import logging
from dataclasses import asdict
from pathlib import Path

import pytest

from modis_vcf.model import DailiesComposite as DC
from modis_vcf.model import TileComposites as TC
from modis_vcf.model.Metrics import Metrics
from modis_vcf.model.ProductTypeMod44 import ProductTypeMod44
from modis_vcf.model.VcfPredict import VcfPredict

TILE, YEAR = 'h12v09', 2019


def _want(**kw):
    w = dict(input='dailies', product='MOD44B', sensors=['terra'], aquaFill=False, options=asdict(DC.CompositeOptions()),
             keys=None)
    w.update(kw)
    return w


def _root(tmp_path):
    r = tmp_path / 'metrics' / TILE / str(YEAR)
    r.mkdir(parents=True)
    return r


def _noBuild(monkeypatch):
    """buildTile without compositing: every period counts as done, no input summary."""
    monkeypatch.setattr(TC.DC, 'isDone', lambda *a: True)
    monkeypatch.setattr(TC, '_inputs', lambda *a: {})


# 1. MOD44C -> dailies in one root -----------------------------------------------------------------------------------------
def test_build_refuses_a_mod44c_root(tmp_path):
    r = _root(tmp_path)
    (r / '3-Metrics').mkdir()
    (r / '3-Metrics' / 'CUnsMean13-Band_1.tif').write_bytes(b'x')           # a cached MOD44C metric
    with pytest.raises(RuntimeError, match='no record of a dailies build'):
        TC.buildTile(TILE, YEAR, str(tmp_path), r)
    assert not (r / TC.REQUEST).exists() and not (r / TC.SOURCE).exists()


def test_build_accepts_empty_folders(tmp_path, monkeypatch):
    """Metrics makes empty 1-Days / 2-Composites / 3-Metrics folders; they are not foreign outputs."""
    r = _root(tmp_path)
    for n in ('1-Days', '2-Composites', '3-Metrics'):
        (r / n).mkdir()
    _noBuild(monkeypatch)
    have = TC.buildTile(TILE, YEAR, str(tmp_path), r, workers=1)
    assert have['product'] == 'MOD44B' and (r / TC.SOURCE).exists() and not (r / TC.REQUEST).exists()


def test_metrics_dailies_run_refuses_mod44c_cache(tmp_path):
    r = _root(tmp_path)
    (r / '3-Metrics').mkdir()
    (r / '3-Metrics' / 'CUnsMean13-Band_1.tif').write_bytes(b'x')
    with pytest.raises(RuntimeError, match='holds MOD44C composites or metrics'):
        Metrics(TILE, YEAR, ProductTypeMod44(None, noInput=True), tmp_path / 'metrics', logging.getLogger('t'))


def test_metrics_mod44c_run_refuses_dailies_root(tmp_path):
    r = _root(tmp_path)
    (r / TC.SOURCE).write_text(json.dumps(_want()))
    with pytest.raises(RuntimeError, match='holds composites from dailies'):
        Metrics(TILE, YEAR, ProductTypeMod44(tmp_path), tmp_path / 'metrics', logging.getLogger('t'))


def test_metrics_same_input_still_opens(tmp_path):
    r = _root(tmp_path)
    (r / TC.SOURCE).write_text(json.dumps(_want()))
    Metrics(TILE, YEAR, ProductTypeMod44(None, noInput=True), tmp_path / 'metrics', logging.getLogger('t'))
    Metrics('h12v08', YEAR, ProductTypeMod44(tmp_path), tmp_path / 'metrics', logging.getLogger('t'))   # MOD44C, no record


# 2. restart with another keys file (or other options) -----------------------------------------------------------------------
def test_restart_with_another_request_is_refused(tmp_path):
    r = _root(tmp_path)
    (r / TC.REQUEST).write_text(json.dumps(_want(keys=dict(manifest='old.parq', n=10, sha256='abc'))))
    (r / '2-Composites').mkdir()
    (r / '2-Composites' / 'MOD44-h12v09-2019065-Band_1.bin').write_bytes(b'x')   # a period of the old build
    with pytest.raises(RuntimeError, match='was started here with'):
        TC.buildTile(TILE, YEAR, str(tmp_path), r)                         # full tile now: another request
    assert not (r / TC.SOURCE).exists()


def test_restart_with_the_same_request_resumes(tmp_path, monkeypatch):
    r = _root(tmp_path)
    (r / TC.REQUEST).write_text(json.dumps(_want()))
    (r / '2-Composites').mkdir()
    (r / '2-Composites' / 'MOD44-h12v09-2019065-Band_1.bin').write_bytes(b'x')
    _noBuild(monkeypatch)
    have = TC.buildTile(TILE, YEAR, str(tmp_path), r, workers=1)
    assert {k: have[k] for k in _want()} == _want() and not (r / TC.REQUEST).exists()


def test_request_recorded_before_workers(tmp_path, monkeypatch):
    r = _root(tmp_path)
    seen = []
    monkeypatch.setattr(TC, '_one', lambda j: seen.append((r / TC.REQUEST).exists()) or ('terra', j[1]))
    monkeypatch.setattr(TC, '_inputs', lambda *a: {})
    TC.buildTile(TILE, YEAR, str(tmp_path), r, workers=1)
    assert seen and all(seen)


# 4. a cleaned root is not "already built" -----------------------------------------------------------------------------------
def _finished(r, missing=()):
    for p in DC.periods(YEAR):
        if p in missing:
            continue
        Path(DC.diagName(str(r), TILE, p, 'summary.json')).parent.mkdir(parents=True, exist_ok=True)
        Path(DC.diagName(str(r), TILE, p, 'summary.json')).write_text('{}')
        for b in DC.BANDS:
            Path(DC.compositeName(str(r), TILE, p, b)).parent.mkdir(parents=True, exist_ok=True)
            Path(DC.compositeName(str(r), TILE, p, b)).write_bytes(b'x')
    (r / TC.SOURCE).write_text(json.dumps(_want()))


def test_finished_root_is_reused(tmp_path):
    r = _root(tmp_path)
    _finished(r)
    assert TC.buildTile(TILE, YEAR, str(tmp_path), r)['product'] == 'MOD44B'


def test_cleaned_root_is_not_reported_built(tmp_path):
    r = _root(tmp_path)
    _finished(r, missing=('2019113',))
    with pytest.raises(RuntimeError, match='2019113 are missing'):
        TC.buildTile(TILE, YEAR, str(tmp_path), r)


# 3 and 6. prediction checks first -------------------------------------------------------------------------------------------
def _vp(tmp_path, product=None):
    v = object.__new__(VcfPredict)
    v._metricsDir = tmp_path / 'metrics'
    v._product = product
    v._logger = logging.getLogger('t')
    v._treeCoverRf = object()
    return v


def test_keys_composites_never_make_a_map(tmp_path, monkeypatch):
    r = _root(tmp_path)
    (r / TC.SOURCE).write_text(json.dumps(_want(keys=dict(manifest='m.parq', n=10, sha256='abc'))))
    v = _vp(tmp_path)
    monkeypatch.setattr(v, '_runPrediction', lambda *a, **k: pytest.fail('predicted from keys-mode composites'), raising=False)
    with pytest.raises(ValueError, match='keys mode'):
        v.runTileForYear(TILE, YEAR)


def test_product_mismatch_found_before_prediction(tmp_path, monkeypatch):
    r = _root(tmp_path)
    (r / TC.SOURCE).write_text(json.dumps(_want()))
    v = _vp(tmp_path, product='MCD44B')
    monkeypatch.setattr(v, '_runPrediction', lambda *a, **k: pytest.fail('predicted before the product check'), raising=False)
    monkeypatch.setattr(v, '_write', lambda *a, **k: pytest.fail('wrote before the product check'), raising=False)
    with pytest.raises(ValueError, match='asked for MCD44B'):
        v.runTileForYear(TILE, YEAR)
