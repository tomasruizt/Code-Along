"""Copy a CUDA tensor to CPU asynchronously. Fill in the three TODOs.

Run on a CUDA machine: uv run --with torch exercise.py
"""

import torch

source = torch.arange(1024, device="cuda", dtype=torch.float32)
copy_stream = torch.cuda.Stream()
done = torch.cuda.Event()

# TODO 1: Allocate a pinned CPU tensor named host, matching source's shape/dtype.
host = torch.empty_like(source, device="cpu", pin_memory=True)

# TODO 2: Make copy_stream wait for the current stream.
# On copy_stream, copy source to host without blocking, then record done.
copy_stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(copy_stream):
    host.copy_(source, non_blocking=True)
    done.record()

print("CPU can do other work while the copy runs")

# TODO 3: Wait for done before reading host.
done.synchronize()

torch.testing.assert_close(host, torch.arange(1024, dtype=torch.float32))
print("PASS")
