"""Small Colab diagnostic: no source upload, Docling install, or model downloads."""

import json
import os
import sys


def main() -> None:
    print("COLAB_EXEC_OK: the requested script reached the kernel", flush=True)
    print(f"Python: {sys.version.split()[0]}", flush=True)
    print(f"KERNEL_PID: {os.getpid()}", flush=True)
    print("Importing torch...", flush=True)

    import torch

    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        free, total = torch.cuda.mem_get_info(0)
        memory = {
            "free": free,
            "total": total,
            "allocated": torch.cuda.memory_allocated(0),
            "reserved": torch.cuda.memory_reserved(0),
        }
        print(f"CUDA_MEMORY_BYTES: {json.dumps(memory)}", flush=True)
    print("SMOKE_TEST_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
