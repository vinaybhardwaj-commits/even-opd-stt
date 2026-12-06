import modal
image = modal.Image.debian_slim(python_version="3.11")
app = modal.App("even-gpu-probe", image=image)
@app.function(gpu="A100-80GB", timeout=300)
def probe():
    import subprocess
    return subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout
@app.local_entrypoint()
def main():
    print("GPU:", probe.remote())
