# Qwen3-1.7B SDK

On-device Qwen3-1.7B language model SDK that loads encrypted `.pnpu` models and generates streaming or batch text on Qualcomm NPU.

## What's included

| Path | Content |
| --- | --- |
| `pandora_qwen3_1_7b/` | Python package (`from pandora_qwen3_1_7b import LanguageModel`) |
| `include/` | C headers (`pandora_qwen3_1_7b.h`, `pandora_runtime.h`) |
| `lib/` | Prebuilt statically-merged PNPU library and Hexagon DSP libraries under `lib/pnpu/` |
| `SHA256SUMS` | Checksums of the shipped files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_qwen3_1_7b import LanguageModel

with LanguageModel.from_pretrained(
    "models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu",
    context_length=8192,
) as model:
    result = model.generate(
        [{"role": "user", "content": "Explain in two sentences why on-device NPU inference improves privacy and latency."}],
        thinking=False,  # set True with temperature=0.6, top_p=0.95 to enable thinking (read result.thinking)
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
    )
    print(result.text, result.finish_reason)
```

Omitting sampling parameters defaults to greedy decoding. Recommended sampling profiles:

| Mode | `do_sample` | `temperature` | `top_p` | `top_k` |
| --- | --- | --- | --- | --- |
| Non-thinking (`thinking=False`) | `True` | `0.7` | `0.8` | `20` |
| Thinking (`thinking=True`) | `True` | `0.6` | `0.95` | `20` |

If endless repetitions occur, you may optionally pass `presence_penalty` between `0` and `2` (for example `1.5`).

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
