"""Coverage from real directory and ZIP stores, without reading radiance data."""
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from emma_gpm.seviri import THERMAL_CHANNELS
from emma_gpm.ssl_archive_stores import inventory_archive, open_archive_store
from emma_gpm.ssl_archive_coverage import archive_coverage


def make_day(root, day, times):
    path=root/f'{day[:4]}/{day}.zarr';path.parent.mkdir(parents=True,exist_ok=True)
    ds=xr.Dataset({'seviri':(('time','channel','y','x'),np.full((len(times),7,225,226),270,np.float16))},
        coords=dict(time=times,channel=list(THERMAL_CHANNELS),x=np.linspace(-10,10,226),y=np.linspace(40,50,225)),
        attrs=dict(projection_wkt='EPSG:4326',units='K',calibration='brightness_temperature'))
    ds.to_zarr(path,zarr_format=2,consolidated=True,encoding={'seviri':{'chunks':(1,7,224,224)}})
    return path


def bundle(source, root, *, omit=None):
    target=root/'_bundles'/source.parent.name/(source.name+'.zip');target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(source.rglob('*')):
            if p.is_file() and p.relative_to(source).as_posix()!=omit:z.write(p,p.relative_to(source).as_posix())
    return target


def test_zip_and_directory_coverage_match_across_year_without_radiance_reads(tmp_path,monkeypatch):
    local=tmp_path/'local';nas=tmp_path/'nas'
    first=make_day(local,'20201231',pd.date_range('2020-12-31T23:00',periods=12,freq='5min'))
    second=make_day(local,'20210101',pd.date_range('2021-01-01',periods=20,freq='5min'))
    bundle(first,nas);bundle(second,nas)
    old_open=zipfile.ZipFile.open
    def metadata_only(self,name,*args,**kwargs):
        key=name.filename if hasattr(name,'filename') else str(name)
        if key.startswith('seviri/') and key.removeprefix('seviri/')[0].isdigit():
            raise AssertionError('Coverage must not read radiance chunks')
        return old_open(self,name,*args,**kwargs)
    monkeypatch.setattr(zipfile.ZipFile,'open',metadata_only)
    a=inventory_archive(local,0);b=inventory_archive(nas,0)
    assert len(a['stores'])==len(b['stores'])==2 and not b['skipped']
    assert b['storage_counts']==dict(directory=0,zip=2)
    da,sa=archive_coverage(a);db,sb=archive_coverage(b)
    assert sa==sb and sa['frames']==32 and sa['temporal_windows']==17
    assert sa['crop_candidates']==102 and sa['cross_midnight_windows']==12
    pd.testing.assert_frame_equal(da.drop(columns='store'),db.drop(columns='store'))


def test_mixed_layouts_year_filter_and_identical_duplicate_are_counted_once(tmp_path):
    local=tmp_path/'source';nas=tmp_path/'nas'
    first=make_day(local,'20201231',pd.date_range('2020-12-31T23:00',periods=12,freq='5min'))
    second=make_day(local,'20210101',pd.date_range('2021-01-01',periods=20,freq='5min'))
    bundle(first,nas);bundle(second,nas)
    dest=nas/'2020'/first.name;dest.parent.mkdir();shutil.copytree(first,dest)
    result=inventory_archive(nas,0)
    assert result['storage_counts']==dict(directory=1,zip=1)
    assert len(result['duplicate_representations'])==1
    assert archive_coverage(result)[1]['frames']==32
    filtered=inventory_archive(nas,0,years=[2021])
    assert len(filtered['stores'])==1 and filtered['stores'][0]['store'].endswith('20210101.zarr.zip')
    (dest/'seviri/0.0.0.0').unlink()
    with pytest.raises(ValueError,match='Inconsistent duplicate'):inventory_archive(nas,0)


def test_absent_physical_chunk_stays_a_gap_in_zip_inventory(tmp_path):
    local=tmp_path/'source';nas=tmp_path/'nas'
    first=make_day(local,'20200101',pd.date_range('2020-01-01',periods=17,freq='5min'))
    (first/'seviri/8.0.0.0').unlink();bundle(first,nas)
    a=inventory_archive(local,0);b=inventory_archive(nas,0)
    assert archive_coverage(a)[1]==archive_coverage(b)[1]
    assert archive_coverage(b)[1]['temporal_windows']==0


def test_unstable_or_missing_coordinate_bundle_is_skipped(tmp_path):
    first=make_day(tmp_path/'source','20200101',pd.date_range('2020-01-01',periods=16,freq='5min'))
    nas=tmp_path/'nas';target=bundle(first,nas)
    unstable=inventory_archive(nas,60)
    assert not unstable['stores'] and 'stable' in unstable['skipped'][0]['reason']
    target.unlink();bundle(first,nas,omit='time/0')
    result=inventory_archive(nas,0)
    assert not result['stores'] and 'incomplete' in result['skipped'][0]['reason']


def test_zip_change_after_inventory_is_rejected(tmp_path):
    first=make_day(tmp_path/'source','20200101',pd.date_range('2020-01-01',periods=16,freq='5min'))
    nas=tmp_path/'nas';target=bundle(first,nas)
    result=inventory_archive(nas,0)
    with target.open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='ZIP changed'):
        with open_archive_store(nas,result['stores'][0]):pass


def test_outer_mtime_change_does_not_invalidate_unchanged_zip_content(tmp_path):
    import os
    first=make_day(tmp_path/'source','20200101',pd.date_range('2020-01-01',periods=16,freq='5min'))
    nas=tmp_path/'nas';target=bundle(first,nas)
    result=inventory_archive(nas,0);before=archive_coverage(result)[1]
    info=target.stat();os.utime(target,ns=(info.st_atime_ns,info.st_mtime_ns+10_000_000_000))
    assert archive_coverage(result)[1]==before


def test_same_size_zip_replacement_with_preserved_mtime_changes_index(tmp_path):
    import copy,os
    first=make_day(tmp_path/'source','20200101',pd.date_range('2020-01-01',periods=16,freq='5min'))
    nas=tmp_path/'nas';target=bundle(first,nas)
    result=inventory_archive(nas,0);original=target.stat();temporary=target.with_suffix('.replacement')
    with zipfile.ZipFile(target) as a,zipfile.ZipFile(temporary,'w') as b:
        for info in a.infolist():
            data=a.read(info.filename)
            if info.filename=='.zattrs':
                assert b'"K"' in data
                data=data.replace(b'"K"',b'"Q"')
            b.writestr(copy.copy(info),data)
    assert temporary.stat().st_size==original.st_size
    temporary.replace(target);os.utime(target,ns=(original.st_atime_ns,original.st_mtime_ns))
    with pytest.raises(ValueError,match='ZIP index changed'):
        with open_archive_store(nas,result['stores'][0]):pass


def test_transient_mtime_during_inventory_does_not_drop_intact_bundle(tmp_path,monkeypatch):
    import emma_gpm.ssl_archive_stores as module
    first=make_day(tmp_path/'source','20200101',pd.date_range('2020-01-01',periods=16,freq='5min'))
    nas=tmp_path/'nas';bundle(first,nas)
    original=module._signature;calls=0
    def varying_mtime(path):
        nonlocal calls
        calls+=1
        result=original(path);result['mtime_ns']+=calls*1_000_000
        return result
    monkeypatch.setattr(module,'_signature',varying_mtime)
    result=inventory_archive(nas,0)
    assert len(result['stores'])==1 and not result['skipped']
    assert len(result['zip_mtime_changes'])==1
    assert archive_coverage(result)[1]['frames']==16
