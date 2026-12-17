"""Compare the complete frozen GPU matrix and render matched test clips."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from build_extended_test_videos import render_comparison_video


def scores(metrics):
    ct = metrics['ct']['iou']
    return dict(cma_iou=metrics['cma']['iou'][1], low_cloud=ct[1], mid_cloud=ct[2],
                high_opaque=ct[3], cirrus=ct[4], active_csi=metrics['rdt']['active_convection']['csi'][1],
                ot_iou=metrics['rdt']['iou'][4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/subpatch_gpu_ab.json'))
    parser.add_argument('--ffmpeg', help='Path to the ffmpeg executable')
    args = parser.parse_args()
    if args.ffmpeg:
        matplotlib.rcParams['animation.ffmpeg_path'] = args.ffmpeg
    plan = json.loads(args.plan.read_text())
    dataset, output = Path(plan['dataset']), Path(plan['output'])
    manifest = (dataset/'manifest.json').read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    samples = json.loads(manifest)['samples']
    rows, subpatch, folders = [], {}, {}
    for experiment in plan['experiments']:
        config = {**plan['defaults'], **experiment}
        name = config['name']
        folder = output/name
        identity = json.loads((folder/'identity.json').read_text())
        result = json.loads((folder/'result.json').read_text())
        if identity['dataset_manifest_sha256'] != digest or result['config'] != config or not result['encoder_unchanged']:
            raise ValueError(f'Incompatible result for {name}')
        folders[name] = folder
        if config['decoder'] == 'subpatch':
            subpatch[name] = result['best_validation']['losses']['total']
        for mode, evaluation in {'all_channels': result['test'], **result['interventions']}.items():
            rows.append(dict(model=name, intervention=mode, bucket='all', **scores(evaluation['metrics'])))
            for bucket, metrics in sorted(evaluation.get('metrics_by_bucket', {}).items()):
                rows.append(dict(model=name, intervention=mode, bucket=bucket, **scores(metrics)))
    best = min(subpatch, key=subpatch.get)
    print(f'Minimum validation loss among SubPatch models: {best} ({subpatch[best]:.6f})')
    with (output/'test_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    videos = output/'videos'
    videos.mkdir(exist_ok=True)
    examples = sorted(folders[best].glob('example_*.npz'))
    if len(examples) != plan['defaults']['example_count']:
        raise ValueError('Incomplete test gallery')
    for example in examples:
        index = int(example.stem.split('_')[-1])
        row = samples[index]
        if row['split'] != 'test':
            raise ValueError('Gallery expects held-out test clips')
        clip = np.load(dataset/row['clip'])
        meta = dict(row, day=row['start_time'][:10], regime_note=f"Bucket {row['bucket']}")
        for prefix, source in [('G2','Leo10K'), ('G3','Leo131K')]:
            for control in ('Trilinear','SubPatch'):
                names = [f'{prefix}-Trilinear-{source}', f'{prefix}-SubPatch-{source}', f'G0-{control}-RandBase']
                entries = []
                for name, color in zip(names, ['#166534','#7e22ce','#475569']):
                    with np.load(folders[name]/example.name) as archive:
                        entries.append((name, dict(archive), color))
                path = videos/f"{row['id']}_{source}_{control}.mp4"
                if not path.exists():
                    temporary = path.with_suffix('.part.mp4')
                    temporary.unlink(missing_ok=True)
                    render_comparison_video(clip, meta, entries, temporary, 'Probing GPU · CMA / CT / RDT')
                    temporary.replace(path)


if __name__ == '__main__':
    main()
