"""Metadata-only coverage of directory Zarr v2 stores and immutable ZIP bundles.

This supports archive inventory/plots. Dataset builders that require filesystem
chunk paths still need extracted/staged directories. No radiance chunks are read.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd

from .seviri import THERMAL_CHANNELS


def _signature(path):
    info = path.stat()
    return dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def _index_digest(entries):
    # The ZIP's own index binds names, chunk CRCs, sizes and locations. Unlike
    # an outer filesystem mtime, it is invariant under read/access bookkeeping.
    values = [(i.filename, i.CRC, i.file_size, i.compress_size, i.header_offset,
               i.compress_type) for i in entries]
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


@contextmanager
def open_archive_store(root, record):
    import xarray as xr
    path = Path(root)/record['store']
    if record.get('storage') == 'zip':
        from zarr.storage import ZipStore
        if record.get('zip_signature') and _signature(path)['bytes'] != record['zip_signature']['bytes']:
            raise ValueError(f'ZIP changed after inventory: {path}')
        if record.get('zip_index_sha256'):
            with zipfile.ZipFile(path) as archive:
                if _index_digest(archive.infolist()) != record['zip_index_sha256']:
                    raise ValueError(f'ZIP index changed after inventory: {path}')
        with ZipStore(path, mode='r') as storage:
            with xr.open_zarr(storage, consolidated=True, chunks=None) as ds:
                yield ds
    else:
        with xr.open_zarr(path, consolidated=True, chunks=None) as ds:
            yield ds


def _zip_record(path, root, cutoff):
    from .ssl_dataset import array_chunks
    signature = _signature(path)
    if signature['bytes'] <= 0 or path.stat().st_ctime > cutoff:
        raise ValueError('ZIP bundle not yet complete/stable')
    relative = path.relative_to(root).as_posix()
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        index_sha256 = _index_digest(entries)
        names = {info.filename: info for info in entries}
        if len(names) != len(entries):
            raise ValueError('Duplicate ZIP members')
        metadata = json.loads(archive.read('.zmetadata'))['metadata']
        headers = ['.zmetadata', '.zgroup', '.zattrs']
        for name in ('time', 'channel', 'x', 'y', 'seviri'):
            headers.extend(f'{name}/{key}' for key in ('.zarray', '.zattrs'))
            if name != 'seviri':
                headers.extend(p.as_posix() for p in array_chunks(Path(), name, metadata))
        if not all(name in names and names[name].file_size > 0 for name in headers):
            raise ValueError('Coordinate or metadata ZIP members are incomplete')
        hashes = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in headers}
        spec = metadata['seviri/.zarray']
        if spec.get('zarr_format') != 2 or spec.get('dimension_separator', '.') != '.':
            raise ValueError('Expected dot-separated Zarr v2 chunks')
        if spec['chunks'][:2] != [1, 7] or spec['shape'][1] != 7:
            raise ValueError('Expected one instant and seven channels per chunk')
        if metadata['seviri/.zattrs'].get('_ARRAY_DIMENSIONS') != ['time', 'channel', 'y', 'x']:
            raise ValueError('Unexpected radiance dimensions')
        item = dict(store=relative, storage='zip', zip_signature=signature,
                    zip_index_sha256=index_sha256)
        with open_archive_store(root, item) as ds:
            times = pd.DatetimeIndex(ds.time.values).as_unit('ns')
            if not times.is_unique or times.hasnans or (times.asi8 % (300*10**9)).any():
                raise ValueError('Invalid or duplicate five-minute timestamps')
            if list(map(str, ds.channel.values)) != list(THERMAL_CHANNELS):
                raise ValueError('Unexpected channel order')
            coords = {axis: np.asarray(ds[axis].values) for axis in ('x', 'y')}
            if any(not (np.all(np.diff(v)>0) or np.all(np.diff(v)<0)) for v in coords.values()):
                raise ValueError('Nonmonotonic spatial coordinates')
        after = _signature(path)
        with zipfile.ZipFile(path) as reread:
            if after['bytes'] != signature['bytes'] or _index_digest(reread.infolist()) != index_sha256:
                raise ValueError('ZIP index changed while being read')
            changed = [name for name, value in hashes.items()
                       if hashlib.sha256(reread.read(name)).hexdigest() != value]
            if changed:
                raise ValueError(f'ZIP coordinate bytes changed while being read: {changed}')
        item['zip_signature'] = after
        if after['mtime_ns'] != signature['mtime_ns']:
            item['outer_mtime_changed'] = dict(before=signature['mtime_ns'], after=after['mtime_ns'])
        present = sorted(info.filename.removeprefix('seviri/') for info in entries
            if info.filename.startswith('seviri/') and info.filename.count('/') == 1
            and not info.filename.removeprefix('seviri/').startswith('.')
            and not info.is_dir() and info.file_size > 0)
    return dict(**item, shape=spec['shape'], chunks=spec['chunks'],
        times=[t.isoformat() for t in times], present=present,
        headers={f'{relative}!/{name}': value for name, value in hashes.items()},
        x_increasing=bool(coords['x'][-1]>coords['x'][0]),
        y_increasing=bool(coords['y'][-1]>coords['y'][0]))


def _logical_day(record):
    name = record['store'].replace('\\', '/').rsplit('/', 1)[-1]
    return name.removesuffix('.zip').removesuffix('.zarr')


def _coverage_identity(record):
    prefix = record['store'].replace('\\', '/') + ('!/' if record.get('storage') == 'zip' else '/')
    return dict(shape=record['shape'], chunks=record['chunks'], times=record['times'],
        present=sorted(record['present']),
        headers={name.replace('\\', '/').removeprefix(prefix): value for name, value in record['headers'].items()})


def inventory_archive(root, stable_seconds=60, *, years=None, progress=None):
    """Inventory legacy directories and published _bundles without extracting.

    Two representations of a day are counted once only when their coverage
    metadata match exactly; inconsistent duplicates fail rather than hiding gaps.
    File hashes in ZIP header keys use 'bundle.zip!/member' notation.
    """
    from .ssl_dataset import inventory_upload
    root = Path(root).expanduser().resolve()
    years = sorted(set(map(int, years))) if years is not None else None
    result = inventory_upload(root, stable_seconds, years=years, progress=progress)
    result.update(root=str(root), inventory_version=3, years=years, duplicate_representations=[])
    by_day = {_logical_day(item): item for item in result['stores']}
    candidates = set(root.glob('[0-9][0-9][0-9][0-9]/*.zarr.zip'))
    candidates.update((root/'_bundles').glob('[0-9][0-9][0-9][0-9]/*.zarr.zip'))
    cutoff = time.time()-stable_seconds
    for path in sorted(candidates):
        if years is not None and int(path.parent.name) not in years:
            continue
        skip_reason = None
        try:
            item = _zip_record(path, root, cutoff)
            day = _logical_day(item)
            if day in by_day:
                if _coverage_identity(item) != _coverage_identity(by_day[day]):
                    raise ValueError(f'Inconsistent duplicate day representations: {day}')
                result['duplicate_representations'].append(dict(store=item['store'],
                    used=by_day[day]['store'], reason='identical coverage metadata; counted once'))
            else:
                result['stores'].append(item)
                by_day[day] = item
        except ValueError as error:
            if str(error).startswith('Inconsistent duplicate'):
                raise
            result['skipped'].append(dict(store=str(path.relative_to(root)), reason=str(error)))
            skip_reason = str(error)
        except (FileNotFoundError, KeyError, OSError, zipfile.BadZipFile) as error:
            result['skipped'].append(dict(store=str(path.relative_to(root)), reason=str(error)))
            skip_reason = str(error)
        if progress:
            progress(dict(stage='inventory_zip', store=str(path.relative_to(root)),
                          accepted=len(result['stores']), skipped=len(result['skipped']),
                          **({'skip_reason': skip_reason} if skip_reason is not None else {})))
    result['storage_counts'] = {kind: sum(r.get('storage', 'directory') == kind for r in result['stores'])
                                for kind in ('directory', 'zip')}
    result['zip_mtime_changes'] = [dict(store=r['store'], **r['outer_mtime_changed'])
        for r in result['stores'] if r.get('outer_mtime_changed')]
    return result
