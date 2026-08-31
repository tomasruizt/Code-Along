import os

import torch
import nvtx


local_rank = int(os.environ["LOCAL_RANK"])
rank = int(os.environ["RANK"])
torch.cuda.set_device(local_rank)
torch.distributed.init_process_group(
    backend="nccl",
    rank=rank,
    world_size=int(os.environ["WORLD_SIZE"]),
    device_id=local_rank,
)

device = torch.device("cuda", local_rank)
batch = 256
m = 4096
x_shape = (batch, m)
w1_shape = (x_shape[1], m)
w2_shape = (w1_shape[1], m)
lr = 1e-8
iterations = 10

# Keep model weights identical across ranks; use rank-local data.
torch.manual_seed(0)
w1 = torch.randn(w1_shape, device=device)
w2 = torch.randn(w2_shape, device=device)

torch.manual_seed(rank)
x = torch.randn(x_shape, device=device)
target = torch.randn((batch, w2_shape[1]), device=device)


def train_step(run_sequentially: bool):
    # FORWARD PASS
    z = x @ w1
    h = torch.relu(z)
    y = h @ w2

    # GRAD DERIVATION IN learning-plan.md
    grad_y = y - target
    grad_w2 = h.T @ grad_y
    w2_work = torch.distributed.all_reduce(
        grad_w2, op=torch.distributed.ReduceOp.AVG, async_op=True
    )
    if run_sequentially:
        w2_work.wait()

    grad_h = grad_y @ w2.T
    grad_z = grad_h * (z > 0)
    grad_w1 = x.T @ grad_z
    w1_work = torch.distributed.all_reduce(
        grad_w1, op=torch.distributed.ReduceOp.AVG, async_op=True
    )

    # UPDATE WEIGHTS
    if not run_sequentially:
        w2_work.wait()
    w2.add_(grad_w2, alpha=-lr)

    w1_work.wait()
    w1.add_(grad_w1, alpha=-lr)


def profiled_region():
    for _ in range(iterations):
        with nvtx.annotate("sequential", color="blue"):
            train_step(run_sequentially=True)
    for _ in range(iterations):
        with nvtx.annotate("overlapped", color="orange"):
            train_step(run_sequentially=False)


# Warmup
profiled_region()

# Drain all warmup work before starting the capture.
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
try:
    # Re-align ranks after potentially asymmetric profiler startup.
    torch.distributed.barrier()
    # Drain the NCCL barrier before launching the measured training steps.
    torch.cuda.synchronize()
    profiled_region()
    # Ensure all measured GPU work is captured before stopping the profiler.
    torch.cuda.synchronize()
finally:
    torch.cuda.cudart().cudaProfilerStop()
    torch.distributed.destroy_process_group()


print("finished!")
