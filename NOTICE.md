# Third-party notices

The original code in this repository is licensed under GNU GPL version 3 only. The following source portions have upstream notices and are redistributed in source form with their terms.

| Path | Origin | License |
| --- | --- | --- |
| `kernels/sage/` | SageAttention commit `d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5`. The source marks the changes for compact K/V addressing and its Windows wrapper. | [Apache 2.0](licenses/SageAttention-Apache-2.0.txt) |
| `kernels/flashinfer/` | FlashInfer commit `d0cbb476cf4041a619523c325109b4d51f2a45f1`. The source marks the specialization of the SM120 FP8 GEMM for Krea QKV and SwiGLU. | [Apache 2.0](licenses/FlashInfer-Apache-2.0.txt) · [FlashInfer NOTICE](licenses/FlashInfer-NOTICE.txt) |

Sources are available from their original projects. [SageAttention source](https://github.com/thu-ml/SageAttention/tree/d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5) · [FlashInfer SM120 kernel](https://github.com/flashinfer-ai/flashinfer/blob/d0cbb476cf4041a619523c325109b4d51f2a45f1/csrc/cake_minimax_h3_sm120_quant_fc1_swiglu_sm120a.cu)

ComfyUI is an external GPL-3.0 dependency. The source build downloads the independently licensed cuBLASLt library directly from NVIDIA. Krea model weights are obtained separately under their applicable terms. [ComfyUI license](https://github.com/Comfy-Org/ComfyUI/blob/63e5bf594339f676b4b15e072529873e3448409e/LICENSE) · [NVIDIA CUDA license](https://docs.nvidia.com/cuda/eula/index.html) · [Krea model card](https://huggingface.co/Comfy-Org/Krea-2)
