# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its PNPU runtime and Hexagon DSP libraries. No separate runtime installation or path configuration is required.

## Targets

A single encrypted `.pnpu` package works across all supported SoCs (QCS6490 is not supported by PNPU):

| SoC | Target folder | Variants |
| --- | --- | --- |
| QCS8550 | `targets/pnpu` | `Qwen3-1.7B-Q4_K_M.pnpu`, `Qwen3-1.7B-Q4_0.pnpu` |
| QCS9075 | `targets/pnpu` | `Qwen3-1.7B-Q4_K_M.pnpu`, `Qwen3-1.7B-Q4_0.pnpu` |
| QCS8625 | `targets/pnpu` | `Qwen3-1.7B-Q4_K_M.pnpu`, `Qwen3-1.7B-Q4_0.pnpu` |
| QCS8275 | `targets/pnpu` | `Qwen3-1.7B-Q4_K_M.pnpu`, `Qwen3-1.7B-Q4_0.pnpu` |

## Download

From the Demo root, in the activated environment, download the recommended `Q4_K_M` package (run `hf auth login` first if the repository is private):

```bash
hf download APLUX-Pandora/Qwen3-1.7B --local-dir models --include "targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu"
```

To download all PNPU variants:

```bash
hf download APLUX-Pandora/Qwen3-1.7B --local-dir models --include "targets/pnpu/*"
```

## Folder layout

After the download, `models/` looks like this:

```text
models/
└── targets/
    └── pnpu/
        ├── Qwen3-1.7B-Q4_K_M.pnpu   # recommended
        └── Qwen3-1.7B-Q4_0.pnpu     # optional (faster, smaller)
```

`hf download` verifies each large file's checksum. Pass the explicit `.pnpu` file path when loading the model.

## PNPU backend

The SDK uses self-contained, fully encrypted `.pnpu` packages bound to live Aidlux LMS authorization. Plaintext, tampered, or unencrypted model files are rejected with `InputError`.

| Variant | File | Size |
| --- | --- | --- |
| `Q4_K_M` (recommended) | `targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu` | ~1.03 GiB |
| `Q4_0` (faster, smaller) | `targets/pnpu/Qwen3-1.7B-Q4_0.pnpu` | ~0.99 GiB |

Pass the explicit file path when loading:
- Python SDK: `LanguageModel.from_pretrained("models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu")`
- OpenAI server / Web UI: `sh openai/start.sh --model-file models/targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu`

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `Model file does not exist or is unreadable` | Download `targets/pnpu/Qwen3-1.7B-Q4_K_M.pnpu` into `models/` using the `hf download` command above. |
| `Only encrypted .pnpu model packages are accepted` | Use the encrypted `.pnpu` package from `APLUX-Pandora/Qwen3-1.7B`; plaintext models are not accepted. |
| `Failed to open or authenticate .pnpu model package` | Re-download the `.pnpu` file (the file may be corrupted or truncated) and verify `sudo lms check`. |
| Authorization / LMS error on load | Run `sudo lms check` and verify device activation returns `true`. |
| Port 7860 already in use | Pass `--port <free-port>` to `sh openai/start.sh`. |
