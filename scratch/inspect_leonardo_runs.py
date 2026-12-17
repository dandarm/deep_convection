import subprocess

cmd = """ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL ddarmien@login.leonardo.cineca.it "python3 - << 'EOF'
import json, glob, os

runs = [
    'ssl_131072_20261102',
    'ddp_base_future_150_20261104',
    'ddp_base_future_150_retry_20261107',
    'ddp_calendar_base_future_250_20261110',
    'ddp_spaced_iou020_base_future_250_20261110'
]

base = '/leonardo_work/IscrC_SAME-D2/deep_convection'
for r in runs:
    p = os.path.join(base, r)
    cfg_files = glob.glob(p + '/**/run_config.json', recursive=True)
    csv_files = glob.glob(p + '/**/loss_epochs.csv', recursive=True)
    print('=== RUN:', r, '===')
    for c in csv_files:
        try:
            lines = open(c).readlines()
            print('  csv:', c, 'epochs:', len(lines)-1)
        except Exception as e:
            print('  csv error:', e)
    for f in cfg_files:
        try:
            d = json.load(open(f))
            st = d.get('identity', {}).get('stats', {})
            args = d.get('arguments', {})
            print('  cfg:', f)
            print('    model_size:', args.get('model_size'), 'epochs:', args.get('epochs'), 'samples:', st.get('samples'))
            print('    dataset:', args.get('dataset'))
        except Exception as e:
            print('    error reading cfg:', e)
EOF
"
"""

p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print("STDOUT:\n", p.stdout)
print("STDERR:\n", p.stderr)
