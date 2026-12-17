import sys
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

NB_PATH = Path("notebooks/study_seviri_cloud_mask_probe.ipynb")

print("Executing notebook:", NB_PATH)
t0 = time.monotonic()
nb = nbformat.read(NB_PATH, as_version=4)
client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()
nbformat.write(nb, NB_PATH)
print(f"Notebook executed and saved successfully in {time.monotonic() - t0:.1f}s!")
