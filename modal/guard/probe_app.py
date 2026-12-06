import os, modal
app = modal.App("eta-stt-guard-probe")
img = modal.Image.debian_slim(python_version="3.11")
@app.function(gpu=os.environ.get("ETA_GPU","T4"), timeout=int(os.environ.get("ETA_MAX_S","300")), max_containers=1, image=img)
def probe():
    import subprocess; return subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout
@app.local_entrypoint()
def main(): print("GPU:", probe.remote())
