import json
import csv

def read_csv_epochs(path):
    with open(path) as f:
        reader = csv.DictReader(f)
        return list(reader)

# Check ddp_base_future_150_20261104
p1 = '/leonardo_work/IscrC_SAME-D2/deep_convection/ddp_base_future_150_20261104/training'
cfg1 = json.load(open(f'{p1}/run_config.json'))
print("=== DDP_BASE_FUTURE_150_20261104 ===")
print("Model size:", cfg1['arguments'].get('model_size'))
print("Epochs:", cfg1['arguments'].get('epochs'))
print("Objective:", cfg1['arguments'].get('objective'))
print("Dataset:", cfg1['arguments'].get('dataset'))
print("Stats samples:", cfg1['identity']['stats'].get('samples'))
rows1 = read_csv_epochs(f'{p1}/loss_epochs.csv')
print("Loss epochs len:", len(rows1))
print("Epoch 1:", {k: rows1[0][k] for k in ['epoch', 'train_loss', 'validation_score', 'validation_rmse_k']})
print("Epoch 75:", {k: rows1[74][k] for k in ['epoch', 'train_loss', 'validation_score', 'validation_rmse_k']})
print("Epoch 150:", {k: rows1[-1][k] for k in ['epoch', 'train_loss', 'validation_score', 'validation_rmse_k']})

# Check ddp_spaced_iou020_base_future_250_20261110
p2 = '/leonardo_work/IscrC_SAME-D2/deep_convection/ddp_spaced_iou020_base_future_250_20261110/training'
cfg2 = json.load(open(f'{p2}/run_config.json'))
print("\n=== DDP_SPACED_IOU020_BASE_FUTURE_250_20261110 ===")
print("Model size:", cfg2['arguments'].get('model_size'))
print("Epochs:", cfg2['arguments'].get('epochs'))
print("Objective:", cfg2['arguments'].get('objective'))
print("Dataset:", cfg2['arguments'].get('dataset'))
print("Stats samples:", cfg2['identity']['stats'].get('samples'))
rows2 = read_csv_epochs(f'{p2}/loss_epochs.csv')
print("Loss epochs len:", len(rows2))
print("Epoch 1:", {k: rows2[0][k] for k in ['epoch', 'train_loss', 'validation_score', 'validation_rmse_k']})
print("Epoch 125:", {k: rows2[124][k] for k in ['epoch', 'train_loss', 'validation_score', 'validation_rmse_k']})
print("Epoch 250:", {k: rows2[-1][k] for k in ['epoch', 'train_loss', 'validation_score', 'validation_rmse_k']})
