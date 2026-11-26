"""ComfyUI entry point for the optional Krea 2 accelerator."""

import logging
import os


NODE_CLASS_MAPPINGS = {}


if os.environ.get("KREA2_ACCEL") == "1":
    if os.name != "nt":
        logging.getLogger(__name__).warning("Krea 2 Performance needs 64-bit Windows and an SM120 GPU")
    else:
        try:
            from .krea2_accel.runtime import install

            install(fast_io=os.environ.get("KREA2_ACCEL_FAST_IO") == "1")
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            logging.getLogger(__name__).warning("Krea 2 Performance disabled: %s", exc)
