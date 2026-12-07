#!/usr/bin/env python3
"""Copy completed SEVIRI days as verified ZIP_STORED transport bundles.

Source files are never removed or modified. Only owned staging payloads are
removed after verified publication. Extraction is deliberately a separate job.
Uses the standard library and the repository's portable process lock only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import stat
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emma_gpm.file_lock import exclusive_file_lock

BLOCK = 8 * 1024**2
EPHEMERAL = {'native_buffer', 'processing', 'backups', '.rsync-partial'}


def utc():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), message, flush=True)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def discard_cache_hint(path):
    if hasattr(os, 'posix_fadvise'):
        try:
            with Path(path).open('rb') as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # An optimization, not an integrity prerequisite.


def file_info(path):
    info = Path(path).stat()
    return dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                mode=stat.S_IMODE(info.st_mode))


def snapshot(unit):
    directory = Path(unit['source'])
    files = {}
    candidates = directory.iterdir() if unit['kind'] == 'support' else directory.rglob('*')
    for path in sorted(candidates):
        relative = path.relative_to(directory)
        if unit['kind'] == 'audit' and (
            relative.parts[0] in EPHEMERAL or '.rsync-partial' in relative.parts
            or path.name.endswith(('.part', '.lock'))
        ):
            continue
        if path.is_symlink():
            raise ValueError(f'Refusing a symbolic link in source unit: {path}')
        if path.is_file():
            files[relative.as_posix()] = file_info(path)
    if not files:
        raise ValueError(f'Empty source unit: {directory}')
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return files, identity


def build_plan(source, years, allow_unmarked=False):
    source = Path(source).resolve()
    units = []
    for year in years:
        directory = source / str(year)
        if not directory.is_dir():
            raise ValueError(f'Missing source year: {directory}')
        for store in sorted(directory.glob('*.zarr')):
            if store.is_symlink() or not store.is_dir():
                raise ValueError(f'Expected a real daily directory: {store}')
            day = datetime.strptime(store.stem, '%Y%m%d')
            if day.year != year:
                raise ValueError(f'Daily source is in the wrong year: {store}')
            marker = source / '_acquisition' / str(year) / 'completed_days' / (store.stem + '.json')
            metadata = json.loads((store / '.zmetadata').read_text())['metadata']
            shape = metadata['seviri/.zarray']['shape']
            if marker.exists():
                report = json.loads(marker.read_text())
                if report['stored_frames'] != shape[0] or report['day'] != day.strftime('%Y-%m-%d'):
                    raise ValueError(f'Completed-day report disagrees with source: {store}')
            elif not allow_unmarked:
                raise ValueError(f'Missing completed-day marker: {marker}')
            units.append(dict(id=f'{year}/{store.name}', kind='day', source=str(store),
                target=f'{year}/{store.name}.zip', restore=f'{year}/{store.name}',
                frames=shape[0]))
        audit = source / '_acquisition' / str(year)
        if audit.is_dir():
            units.append(dict(id=f'audit/{year}', kind='audit', source=str(audit),
                target=f'_acquisition/{year}.zip', restore=f'_acquisition/{year}'))
    if any(p.is_file() for p in source.iterdir()):
        units.append(dict(id='archive_support', kind='support', source=str(source),
            target='_support/archive_root_files.zip', restore='.'))
    if not units:
        raise ValueError('No source units to copy')
    return dict(version=1, source_root=str(source), years=years, units=units,
        format='ZIP_STORED; original Zarr v2 chunk bytes unchanged',
        audit_exclusions=sorted(EPHEMERAL) + ['*.part', '*.lock'])


def package(unit, staging, notify=lambda **kw: None):
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    payload = staging / 'payload.zip'
    sidecar = staging / 'payload.manifest.json'
    files, identity = snapshot(unit)
    if payload.exists() and sidecar.exists():
        old = json.loads(sidecar.read_text())
        if (old['unit'] == unit and old['source_identity'] == identity
                and payload.stat().st_size == old['zip_bytes']
                and hash_file(payload) == old['zip_sha256']):
            return payload, sidecar, old
    temporary = staging / 'payload.zip.part'
    entries = {}
    total = sum(info['bytes'] for info in files.values())
    copied = 0
    last = time.monotonic()
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for index, (name, info) in enumerate(files.items(), 1):
            path = Path(unit['source']) / name
            # ZIP timestamps have two-second precision; exact nanosecond source
            # timestamps and modes are retained in the manifest for restoration.
            stamp = datetime.fromtimestamp(info['mtime_ns'] / 1e9)
            zip_stamp = stamp.timetuple()[:6] if 1980 <= stamp.year <= 2107 else (1980, 1, 1, 0, 0, 0)
            zip_info = zipfile.ZipInfo(name, zip_stamp)
            zip_info.compress_type = zipfile.ZIP_STORED
            zip_info.external_attr = ((stat.S_IFREG | info['mode']) << 16)
            digest = hashlib.sha256()
            with path.open('rb') as source, archive.open(
                zip_info, 'w', force_zip64=info['bytes'] >= 2**31
            ) as destination:
                for block in iter(lambda: source.read(BLOCK), b''):
                    destination.write(block)
                    digest.update(block)
                    copied += len(block)
                    if time.monotonic() - last >= 5:
                        notify(phase='packing', bytes_done=copied, bytes_total=total,
                               files_done=index, files_total=len(files))
                        last = time.monotonic()
            entries[name] = dict(**info, sha256=digest.hexdigest())
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    if snapshot(unit)[1] != identity:
        raise ValueError(f'Source changed while packaging: {unit["id"]}')
    temporary.replace(payload)
    manifest = dict(version=1, unit=unit, source_identity=identity, files=entries,
        source_bytes=total, zip_bytes=payload.stat().st_size,
        zip_sha256=hash_file(payload), compression='ZIP_STORED')
    atomic_json(sidecar, manifest)
    notify(phase='packed', bytes_done=total, bytes_total=total,
           files_done=len(files), files_total=len(files))
    return payload, sidecar, manifest


def copy_verified(source, destination, *, rate_mib=0, expected_sha256=None, notify=lambda **kw: None):
    """Resume only after byte-comparing the entire existing partial prefix."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = hash_file(source)
    if expected_sha256 is not None and expected != expected_sha256:
        raise ValueError(f'Staged source checksum changed: {source}')
    if destination.exists():
        discard_cache_hint(destination)
        if destination.stat().st_size != source.stat().st_size or hash_file(destination) != expected:
            raise ValueError(f'Existing destination differs; not overwritten: {destination}')
        return dict(sha256=expected, resumed_bytes=source.stat().st_size, already_present=True)
    temporary = destination.with_name(destination.name + '.part')
    resumed = temporary.stat().st_size if temporary.exists() else 0
    if resumed > source.stat().st_size:
        raise ValueError(f'Partial destination exceeds source size: {temporary}')
    if resumed:
        with source.open('rb') as a, temporary.open('rb') as b:
            remaining = resumed
            while remaining:
                size = min(BLOCK, remaining)
                if a.read(size) != b.read(size):
                    raise ValueError(f'Partial prefix differs; retained for inspection: {temporary}')
                remaining -= size
    started = time.monotonic()
    last = started
    copied = resumed
    with source.open('rb') as a, temporary.open('ab') as b:
        a.seek(resumed)
        for block in iter(lambda: a.read(BLOCK), b''):
            b.write(block)
            copied += len(block)
            if rate_mib:
                delay = (copied-resumed)/(rate_mib*2**20) - (time.monotonic()-started)
                if delay > 0:
                    time.sleep(delay)
            if time.monotonic()-last >= 5:
                notify(phase='copying', bytes_done=copied, bytes_total=source.stat().st_size,
                       MiB_s=round((copied-resumed)/max(time.monotonic()-started, 1e-6)/2**20, 2))
                last = time.monotonic()
        b.flush()
        os.fsync(b.fileno())
    notify(phase='verifying_destination', bytes_done=copied, bytes_total=copied)
    discard_cache_hint(temporary)
    if temporary.stat().st_size != source.stat().st_size or hash_file(temporary) != expected:
        raise ValueError(f'Destination checksum differs: {temporary}')
    temporary.replace(destination)
    return dict(sha256=expected, resumed_bytes=resumed, already_present=False)


def receipt_matches(unit, receipt, destination):
    if receipt.get('unit') != unit or snapshot(unit)[1] != receipt['source_identity']:
        raise ValueError(f'Source changed after verified copy: {unit["id"]}')
    for key, info_key in [('payload', 'payload_info'), ('manifest', 'manifest_info')]:
        path = Path(destination) / receipt[key]
        if not path.is_file() or file_info(path) != receipt[info_key]:
            raise ValueError(f'Previously verified destination changed: {path}')
    return True


def require_space(directory, needed, floor_gib):
    available = shutil.disk_usage(directory).free
    if available < needed + floor_gib*2**30:
        raise RuntimeError(f'Insufficient space in {directory}: free={available}, needed={needed}, '
                           f'reserve={floor_gib} GiB; source data are unchanged')


def validate_locations(args):
    source, destination, work = (p.expanduser().resolve() for p in
        [args.source_root, args.destination_root, args.work_dir])
    if destination == source or destination.is_relative_to(source) or work.is_relative_to(source):
        raise ValueError('Destination and work directory must be outside the source archive')
    if not destination.is_dir():
        raise ValueError(f'Destination must already exist (check mount): {destination}')
    required = getattr(args, 'require_mount', None)
    if required is not None:
        required = required.expanduser().resolve()
        if not required.is_mount() or not destination.is_relative_to(required):
            raise ValueError(f'Required destination mount is unavailable: {required}')
    return source, destination, work


def archive_bundle_root(destination):
    """Use annual directories at the root; retain existing legacy copy jobs."""
    destination = Path(destination)
    legacy = destination/'_bundles'
    return legacy if legacy.is_dir() else destination


def run(args):
    source, destination, work = validate_locations(args)
    destination_device = destination.stat().st_dev
    def check_destination():
        validate_locations(args)
        if destination.stat().st_dev != destination_device:
            raise ValueError('Destination filesystem changed during this run; copy stopped')
    if args.copy_mib_s < 0 or args.min_free_gib < 0:
        raise ValueError('Rate and free-space reserve cannot be negative')
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(work/'progress.json', dict(status='running', phase='planning',
        pid=os.getpid(), source_root=str(source), destination_root=str(destination), updated_utc=utc()))
    plan = build_plan(source, args.years, args.allow_unmarked)
    plan['destination_root'] = str(destination)
    plan_path = work/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Plan differs from the saved run; use a new work directory')
    atomic_json(plan_path, plan)
    units = plan['units'][:args.limit_units] if args.limit_units else plan['units']
    log(f'PLAN days={sum(u["kind"]=="day" for u in plan["units"])} '
        f'units={len(plan["units"])} years={args.years} destination={destination}')
    if args.plan_only:
        atomic_json(work/'progress.json', dict(status='planned', pid=os.getpid(),
            total_plan_units=len(plan['units']), updated_utc=utc()))
        return
    bundles = archive_bundle_root(destination)
    bundles.mkdir(exist_ok=True)
    started = time.monotonic()
    state = dict(status='running', pid=os.getpid(), completed_units=0,
        requested_units=len(units), total_plan_units=len(plan['units']),
        completed_payload_bytes=0, source_root=str(source), destination_root=str(destination),
        unit='catalog', unit_index=0)
    def notify(**values):
        if values.get('phase') != state.get('phase'):
            for key in ('bytes_done', 'bytes_total', 'files_done', 'files_total', 'MiB_s', 'percent'):
                state.pop(key, None)
        if values.get('bytes_total'):
            values['percent'] = round(100*values.get('bytes_done', 0)/values['bytes_total'], 1)
        state.update(updated_utc=utc(), **values)
        atomic_json(work/'progress.json', state)
        fields=' '.join(f'{k}={v}' for k,v in values.items())
        log(f'{state["unit_index"]}/{len(units)} {state["unit"]} {fields}')
    try:
        copy_verified(plan_path, bundles/'_catalogs'/work.name/'plan.json')
        for index, unit in enumerate(units, 1):
            check_destination()
            state.update(unit=unit['id'], unit_index=index)
            receipt_path = work/'receipts'/Path(unit['target']).with_suffix('.receipt.json')
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                receipt_matches(unit, receipt, bundles)
                if args.reverify:
                    if hash_file(bundles/receipt['payload']) != receipt['zip_sha256']:
                        raise ValueError(f'Verified payload checksum changed: {unit["id"]}')
                    if hash_file(bundles/receipt['manifest']) != receipt['manifest_sha256']:
                        raise ValueError(f'Verified manifest checksum changed: {unit["id"]}')
                state['completed_units'] += 1
                state['completed_payload_bytes'] += receipt['payload_info']['bytes']
                notify(phase='skip_verified', bytes_done=0, bytes_total=0)
                continue
            files, _ = snapshot(unit)
            estimate = sum(info['bytes'] for info in files.values()) + len(files)*512 + 2**20
            require_space(work, estimate, args.min_free_gib)
            require_space(destination, estimate, args.min_free_gib)
            notify(phase='packing', bytes_done=0, bytes_total=estimate)
            payload, sidecar, manifest = package(unit, work/'staging', notify)
            if json.loads(sidecar.read_text()) != manifest:
                raise ValueError('Staged manifest changed before transfer')
            sidecar_sha256 = hash_file(sidecar)
            check_destination()
            target = bundles/unit['target']
            manifest_target = target.with_name(target.name+'.manifest.json')
            copy_verified(payload, target, rate_mib=args.copy_mib_s,
                          expected_sha256=manifest['zip_sha256'], notify=notify)
            check_destination()
            copy_verified(sidecar, manifest_target, expected_sha256=sidecar_sha256)
            if snapshot(unit)[1] != manifest['source_identity']:
                raise ValueError(f'Source changed before copy completion: {unit["id"]}')
            receipt = dict(version=1, verified_utc=utc(), unit=unit,
                source_identity=manifest['source_identity'], zip_sha256=manifest['zip_sha256'],
                manifest_sha256=sidecar_sha256, payload=unit['target'],
                manifest=str(manifest_target.relative_to(bundles)),
                payload_info=file_info(target), manifest_info=file_info(manifest_target))
            atomic_json(receipt_path, receipt)
            # Only the owned spool is deleted; source Zarr/audit files are retained.
            payload.unlink()
            sidecar.unlink()
            state['completed_units'] += 1
            state['completed_payload_bytes'] += manifest['zip_bytes']
            notify(phase='verified', bytes_done=manifest['zip_bytes'], bytes_total=manifest['zip_bytes'])
        state.update(status='completed', phase='completed', updated_utc=utc(),
                     elapsed_s=time.monotonic()-started)
        atomic_json(work/'progress.json', state)
        log(f'COMPLETED units={len(units)} bytes={state["completed_payload_bytes"]}')
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     updated_utc=utc(), error_type=type(error).__name__, error=str(error))
        atomic_json(work/'progress.json', state)
        atomic_json(work/'last_error.json', state)
        raise


def extract_bundle(payload, sidecar, destination):
    """Restore one bundle into a NEW directory, checking every file before publish.

    Does not delete the ZIP. Existing directories are never merged/overwritten.
    Exact original modification times are restored from the sidecar manifest.
    """
    payload, sidecar, destination = map(Path, [payload, sidecar, destination])
    manifest = json.loads(sidecar.read_text())
    if destination.exists():
        raise ValueError(f'Extraction destination already exists: {destination}')
    if hash_file(payload) != manifest['zip_sha256']:
        raise ValueError('Bundle SHA-256 differs from manifest')
    for name, entry in manifest['files'].items():
        path = PurePosixPath(name)
        if (path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name
                or not path.parts or path.as_posix() != name):
            raise ValueError(f'Unsafe bundle path: {name}')
        if entry['mode'] & ~0o777:
            raise ValueError(f'Unsafe file mode: {name}')
    temporary = destination.with_name(destination.name+'.extracting')
    if temporary.exists():
        raise ValueError(f'Previous extraction staging exists: {temporary}')
    temporary.mkdir(parents=True)
    with zipfile.ZipFile(payload) as archive:
        if len(archive.namelist()) != len(manifest['files']) or set(archive.namelist()) != set(manifest['files']):
            raise ValueError('Bundle member list differs from manifest')
        for name, entry in manifest['files'].items():
            info = archive.getinfo(name)
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f'Non-regular bundle member: {name}')
            path = temporary/name
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            written = 0
            with archive.open(name) as a, path.open('xb') as b:
                for block in iter(lambda: a.read(BLOCK), b''):
                    b.write(block)
                    h.update(block)
                    written += len(block)
                b.flush()
                os.fsync(b.fileno())
            if written != entry['bytes'] or h.hexdigest() != entry['sha256']:
                raise ValueError(f'Extracted member differs: {name}')
            os.chmod(path, entry['mode'])
            os.utime(path, ns=(entry['mtime_ns'],entry['mtime_ns']))
    temporary.replace(destination)
    return manifest


def run_with_error_state(args):
    """Also report planning failures, before the per-unit copy loop starts."""
    try:
        run(args)
    except BaseException as error:
        path = args.work_dir/'progress.json'
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            state = {}
        if state.get('pid') != os.getpid():
            state = dict(pid=os.getpid())
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     updated_utc=utc(), error_type=type(error).__name__, error=str(error))
        atomic_json(path, state)
        atomic_json(args.work_dir/'last_error.json', state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    copy = sub.add_parser('copy')
    copy.add_argument('--source-root', type=Path, required=True)
    copy.add_argument('--destination-root', type=Path, required=True)
    copy.add_argument('--work-dir', type=Path, required=True)
    copy.add_argument('--years', type=int, nargs='+', required=True)
    copy.add_argument('--copy-mib-s', type=float, default=40)
    copy.add_argument('--min-free-gib', type=float, default=50)
    copy.add_argument('--allow-unmarked', action='store_true')
    copy.add_argument('--limit-units', type=int)
    copy.add_argument('--plan-only', action='store_true')
    copy.add_argument('--reverify', action='store_true')
    copy.add_argument('--require-mount', type=Path,
        help='Require this mount point before each unit and before publication')
    extract = sub.add_parser('extract')
    extract.add_argument('--bundle', type=Path, required=True)
    extract.add_argument('--manifest', type=Path, required=True)
    extract.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'extract':
        extract_bundle(args.bundle,args.manifest,args.output)
        log(f'EXTRACTED and verified {args.output}; bundle retained')
    else:
        args.source_root, args.destination_root, args.work_dir = validate_locations(args)
        with exclusive_file_lock(args.work_dir/'copy.lock'):
            if args.plan_only:
                run_with_error_state(args)
                return
            with exclusive_file_lock(archive_bundle_root(args.destination_root)/'.copy.lock'):
                def stop(signum, frame):
                    raise KeyboardInterrupt(f'Copy interrupted by signal {signum}')
                signal.signal(signal.SIGTERM, stop)
                run_with_error_state(args)


if __name__ == '__main__':
    main()
