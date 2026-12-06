# Licensing

This repository contains both open-source and proprietary components:

- **Open-source components (Apache-2.0)**: Demo scripts, examples, OpenAI server integration, SDK Python bindings, `pandora-runtime` and `pandora-openai` wheels, Qwen3-1.7B base model weights and tokenizer, Hugging Face `tokenizers` / `tokenizers-cpp`, and statically linked OpenSSL. See [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
- **Open-source components (MIT)**: `nlohmann/json` (Copyright (c) 2013-2025 Niels Lohmann). See [LICENSES/MIT-nlohmann-json.txt](LICENSES/MIT-nlohmann-json.txt).
- **Proprietary components**: Prebuilt native SDK binaries (`sdk/lib/libpandora_qwen3_1_7b.so*`) and encrypted model packages are governed by the Pandora Model SDK License. See [LICENSES/Pandora-Model-SDK.en.txt](LICENSES/Pandora-Model-SDK.en.txt).
- **Third-party runtime libraries**: Qualcomm QNN Runtime libraries under `sdk/lib/qnn248/` are subject to their accompanying notices in [sdk/lib/qnn248/QNN_NOTICE.txt](sdk/lib/qnn248/QNN_NOTICE.txt).

See [NOTICE](NOTICE) and [sdk/NOTICE](sdk/NOTICE) for full copyright and third-party license notices.
