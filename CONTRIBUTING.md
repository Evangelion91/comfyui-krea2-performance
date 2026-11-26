# Contributing

Reports with a reproducible graph are welcome. Include the GPU and driver, ComfyUI commit, Python and PyTorch versions, installed SageAttention version, launch flags, checkpoint filename, and the relevant dispatch counters. The public example is a useful starting point for a minimal reproduction.

For CUDA or sampling changes, send a paired benchmark with the same input graph, seeds, flags, and hardware. Report median request-to-PNG time, decoded RGB equality, and which kernels actually dispatched. Collect hardware counters separately and specify the metric and time window. Keep prompts and images suitable for public sharing.

The CPU checks run without ComfyUI or a GPU.

```sh
python -m pip install -r benchmarks/requirements.txt
python -m compileall -q __init__.py krea2_accel benchmarks scripts tests
python -m unittest discover -s tests -v
```

For local GPU verification, build from source and follow the paired procedure. [Install and verify](README.md#run-and-verify)
