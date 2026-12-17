"""Integrity and restart guarantees for the archival transport, with real files."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import zipfile

import pytest
from scripts import copy_seviri_archive as copy


def day_source(tmp_path):
    root = tmp_path/'archive'
    store = root/'2020/20200101.zarr'
    (store/'seviri').mkdir(parents=True)
    (store/'.zmetadata').write_text(json.dumps({'metadata':{'seviri/.zarray':{'shape':[2,7,224,224]}}}))
    (store/'seviri/0.0.0.0').write_bytes(bytes(range(256))*12)
    (store/'seviri/1.0.0.0').write_bytes(b'Kelvin bytes, not recompressed'*32)
    os.utime(store/'seviri/0.0.0.0',ns=(0,123456789))
    marker = root/'_acquisition/2020/completed_days/20200101.json'
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(dict(day='2020-01-01',stored_frames=2)))
    return root,store


def options(tmp_path, source):
    dest=tmp_path/'nas';dest.mkdir()
    return SimpleNamespace(source_root=source,destination_root=dest,work_dir=tmp_path/'work',
        years=[2020],copy_mib_s=0,min_free_gib=0,allow_unmarked=False,
        limit_units=None,plan_only=False,reverify=False,require_mount=None)


def test_package_copy_restore_preserves_every_byte_and_source_time(tmp_path):
    root,store=day_source(tmp_path)
    args=options(tmp_path,root)
    unit=copy.build_plan(root,[2020])['units'][0]
    original,identity=copy.snapshot(unit)
    copy.run(args)
    assert copy.snapshot(unit)==(original,identity)
    target=args.destination_root/'2020/20200101.zarr.zip'
    manifest=target.with_name(target.name+'.manifest.json')
    with zipfile.ZipFile(target) as z:
        assert all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist())
        assert set(z.namelist())==set(original)
    restored=tmp_path/'restored.zarr'
    copy.extract_bundle(target,manifest,restored)
    for name,info in original.items():
        assert (restored/name).read_bytes()==(store/name).read_bytes()
        assert copy.file_info(restored/name)==info
    assert not (args.work_dir/'staging/payload.zip').exists()
    # Audit bundle is included, while original acquisition report stays intact.
    assert (args.destination_root/'_acquisition/2020.zip').is_file()
    copy.run(args)
    state=json.loads((args.work_dir/'progress.json').read_text())
    assert state['status']=='completed' and state['completed_units']==2


def test_resume_compares_partial_prefix_and_preserves_existing_conflicts(tmp_path,monkeypatch):
    monkeypatch.setattr(copy,'BLOCK',64)
    src=tmp_path/'payload.zip';src.write_bytes(bytes(range(256))*5)
    target=tmp_path/'nas/payload.zip';target.parent.mkdir()
    partial=target.with_name(target.name+'.part')
    partial.write_bytes(src.read_bytes()[:100])
    result=copy.copy_verified(src,target)
    assert result['resumed_bytes']==100 and target.read_bytes()==src.read_bytes()
    assert not partial.exists()
    assert copy.copy_verified(src,target)['already_present']
    target.write_bytes(b'pre-existing different user data')
    with pytest.raises(ValueError,match='not overwritten'):copy.copy_verified(src,target)
    assert target.read_bytes()==b'pre-existing different user data'
    target.unlink();partial.write_bytes(b'different interrupted prefix')
    with pytest.raises(ValueError,match='Partial prefix differs'):copy.copy_verified(src,target)
    assert partial.read_bytes()==b'different interrupted prefix' and not target.exists()


def test_changed_source_cannot_be_skipped_after_a_successful_copy(tmp_path):
    root,store=day_source(tmp_path);args=options(tmp_path,root)
    copy.run(args)
    payload=args.destination_root/'2020/20200101.zarr.zip'
    before=copy.hash_file(payload)
    (store/'seviri/0.0.0.0').write_bytes(b'new source version')
    with pytest.raises(ValueError,match='Source changed'):copy.run(args)
    assert copy.hash_file(payload)==before
    assert json.loads((args.work_dir/'progress.json').read_text())['status']=='failed'


def test_source_modification_during_pack_does_not_publish(tmp_path,monkeypatch):
    root,store=day_source(tmp_path);unit=copy.build_plan(root,[2020])['units'][0]
    original=copy.snapshot;calls=0
    def snapshot_then_change(u):
        nonlocal calls
        calls+=1
        if calls==2:(store/'seviri/1.0.0.0').write_bytes(b'modified during packaging')
        return original(u)
    monkeypatch.setattr(copy,'snapshot',snapshot_then_change)
    with pytest.raises(ValueError,match='Source changed while packaging'):
        copy.package(unit,tmp_path/'staging')
    assert not (tmp_path/'staging/payload.zip').exists()


def test_unmarked_days_and_missing_destination_are_not_silently_created(tmp_path):
    root,store=day_source(tmp_path);args=options(tmp_path,root)
    marker=root/'_acquisition/2020/completed_days/20200101.json';marker.unlink()
    with pytest.raises(ValueError,match='Missing completed-day'):copy.build_plan(root,[2020])
    assert copy.build_plan(root,[2020],allow_unmarked=True)
    args.destination_root=tmp_path/'unmounted/missing'
    with pytest.raises(ValueError,match='must already exist'):copy.run(args)
    assert not args.destination_root.exists()


def test_restore_refuses_path_traversal_and_existing_directories(tmp_path):
    payload=tmp_path/'bad.zip'
    with zipfile.ZipFile(payload,'w') as z:z.writestr('../outside',b'bad')
    sidecar=tmp_path/'bad.json'
    sidecar.write_text(json.dumps(dict(zip_sha256=copy.hash_file(payload),
        files={'../outside':dict(bytes=3,sha256=hashlib.sha256(b'bad').hexdigest(),mode=0o644,mtime_ns=0)})))
    out=tmp_path/'restore'
    with pytest.raises(ValueError,match='Unsafe bundle path'):copy.extract_bundle(payload,sidecar,out)
    assert not out.exists() and not (tmp_path/'outside').exists()
    out.mkdir();(out/'user-file').write_text('keep')
    with pytest.raises(ValueError,match='already exists'):copy.extract_bundle(payload,sidecar,out)
    assert (out/'user-file').read_text()=='keep'


def test_corrupt_member_does_not_publish_extracted_store(tmp_path):
    root,_=day_source(tmp_path);unit=copy.build_plan(root,[2020])['units'][0]
    payload,sidecar,manifest=copy.package(unit,tmp_path/'stage')
    manifest['files']['seviri/0.0.0.0']['sha256']='0'*64
    copy.atomic_json(sidecar,manifest)
    out=tmp_path/'restore'
    with pytest.raises(ValueError,match='Extracted member differs'):copy.extract_bundle(payload,sidecar,out)
    assert not out.exists()


def test_changed_nas_payload_is_not_silently_trusted_or_replaced(tmp_path):
    root,_=day_source(tmp_path);args=options(tmp_path,root)
    copy.run(args)
    target=args.destination_root/'2020/20200101.zarr.zip'
    target.write_bytes(b'damaged external replacement')
    with pytest.raises(ValueError,match='Previously verified destination changed'):copy.run(args)
    assert target.read_bytes()==b'damaged external replacement'


def test_space_guard_stops_without_publishing_or_removing_source(tmp_path,monkeypatch):
    root,store=day_source(tmp_path);args=options(tmp_path,root)
    monkeypatch.setattr(copy.shutil,'disk_usage',lambda path:SimpleNamespace(free=0))
    with pytest.raises(RuntimeError,match='Insufficient space'):copy.run(args)
    assert (store/'seviri/0.0.0.0').exists()
    assert not (args.destination_root/'2020/20200101.zarr.zip').exists()
    assert json.loads((args.work_dir/'progress.json').read_text())['status']=='failed'


def test_mount_guard_refuses_an_ordinary_directory(tmp_path):
    root,_=day_source(tmp_path);args=options(tmp_path,root)
    args.require_mount=args.destination_root
    with pytest.raises(ValueError,match='Required destination mount'):copy.run(args)
    assert not args.work_dir.exists()


def test_staged_payload_must_match_the_checksum_sealed_in_manifest(tmp_path):
    payload=tmp_path/'payload.zip';payload.write_bytes(b'original packaged content')
    sealed=copy.hash_file(payload)
    payload.write_bytes(b'corrupted staging data')
    target=tmp_path/'nas/payload.zip'
    with pytest.raises(ValueError,match='Staged source checksum changed'):
        copy.copy_verified(payload,target,expected_sha256=sealed)
    assert not target.exists() and payload.read_bytes()==b'corrupted staging data'


def test_existing_legacy_archive_keeps_its_layout_and_receipts(tmp_path):
    root, _ = day_source(tmp_path)
    args = options(tmp_path, root)
    (args.destination_root/'_bundles').mkdir()
    copy.run(args)
    target = args.destination_root/'_bundles/2020/20200101.zarr.zip'
    assert target.is_file()
    assert not (args.destination_root/'2020').exists()
    args.reverify = True
    copy.run(args)
    # The same relative receipts remain valid after moving annual directories.
    for child in list((args.destination_root/'_bundles').iterdir()):
        child.rename(args.destination_root/child.name)
    (args.destination_root/'_bundles').rmdir()
    copy.run(args)
    assert (args.destination_root/'2020/20200101.zarr.zip').is_file()
