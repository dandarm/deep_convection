"""Bounded retries for transient Windows access to atomically published JSON.

Only report/checkpoint metadata reads change. Arrays, numerical thresholds,
tracking and the frozen scientific protocol remain byte-identical.
"""
import json,time,sys,os
from pathlib import Path

def read_retry(path,reader=None,sleep=time.sleep):
    path=Path(path)
    if reader is None:reader=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    for attempt in range(41):
        try:
            value=reader(path)
            if attempt:
                try:
                    with (Path(__file__).parent/'full_archive_qi_gt050_rdt_overlap_20261214/json_io_retries.log').open('a',encoding='utf-8') as log:
                        log.write(f'{time.time():.3f} pid={os.getpid()} recovered attempts={attempt+1} file={path}\n')
                except OSError:pass
            return value
        except (PermissionError,FileNotFoundError,json.JSONDecodeError):
            if attempt==40:raise
            sleep(min(.02*(attempt+1),.25))

def install():
    import full_archive_rdt_worker_20261214 as w
    w.read=read_retry

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--target',choices=['worker','renderer'],required=True)
    args,remaining=parser.parse_known_args();install()
    if args.target=='worker':import full_archive_rdt_worker_20261214 as target
    else:import full_archive_renderer_20261214 as target
    sys.argv=[target.__file__,*remaining];target.main()

if __name__=='__main__':main()
