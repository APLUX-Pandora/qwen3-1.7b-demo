# Qwen3-1.7B

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/Qwen3-1.7B"><img src="https://img.shields.io/badge/Hugging%20Face-QWEN3--1.7B-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: Qwen3-1.7B"></a>
  <a href="https://github.com/APLUX-Pandora/qwen3-1.7b-demo"><img src="https://img.shields.io/badge/GitHub-QWEN3--1.7B-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: Qwen3-1.7B"></a>
</p>

Run Qwen3-1.7B on Qualcomm on-device NPU with PNPU, streaming, thinking mode, multi-turn KV cache, single-instance concurrency, tool calling, structured output, and an OpenAI-compatible HTTP API and Web UI.

Based on [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/qwen3-1.7b-demo.git
cd qwen3-1.7b-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its PNPU runtime and DSP libraries; no separate runtime installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Install the system packages the Demo needs:

```bash
sudo apt install python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

A single encrypted `.pnpu` model file works across all supported devices. Download the recommended `Q4_K_M` file (run `hf auth login` first for a private repository):

```bash
hf download APLUX-Pandora/Qwen3-1.7B --local-dir models --include "targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu"
```

Available `.pnpu` variants under `targets/pnpu/` (see [Model setup](docs/MODEL_SETUP.md)):

| Variant | File | Size |
| --- | --- | --- |
| `Q4_K_M` (recommended) | `models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu` | ~1.03 GiB |
| `Q4_0` (faster, smaller) | `models/targets/pnpu/Qwen3-1.7B-Q4_0.pnpu` | ~0.99 GiB |

## 3. Run the Web Demo

```bash
sh openai/start.sh --model-file models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu
```

Open the printed `https://<device-ip>:7860/?token=…` address in your browser, accept the certificate warning once, and chat with Qwen3-1.7B (with optional thinking mode, sampling controls, and KV context reset). Stop it with `Ctrl+C`.

## 4. Python Usage

In the same environment, from the Demo root:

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

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## 5. OpenAI API

Call Qwen3-1.7B from any OpenAI client. Start the server on the device (the Web Demo in section 3 is the same server; if it is already running, skip this step):

```bash
sh openai/start.sh --model-file models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu          # API + Web page
sh openai/start.sh --model-file models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu --no-web # API only
```

In a second terminal on the device, from the Demo root:

```bash
source .venv/bin/activate
pip install -r openai/requirements.txt
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7860/v1", api_key="local")
reply = client.chat.completions.create(
    model="Qwen3-1.7B",
    messages=[{"role": "user", "content": "Explain in two sentences why on-device NPU inference improves privacy and latency."}],
    reasoning_effort="none",  # default off; set "medium" with temperature=0.6, top_p=0.95 to enable thinking (read message.reasoning_content)
    temperature=0.7,
    top_p=0.8,
    extra_body={"top_k": 20},
)
print(reply.choices[0].message.content)
```

More in the [OpenAI API guide](openai/README.md): thinking mode, single-instance concurrency (`--max-concurrency`), KV context reset, streaming, multi-turn conversations, curl, and calls from other machines.

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime API](sdk/RUNTIME_API.md): CPU affinity, PNPU performance modes and NPU device selection
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python examples
- [OpenAI API guide](openai/README.md): HTTP endpoints, Web UI, concurrency, and remote access

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
