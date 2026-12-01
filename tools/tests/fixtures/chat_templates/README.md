# Chat-template fixtures

Verbatim copies of the `chat_template.jinja` files shipped with these
Hugging Face repositories, used by `tools/tests/test_thinking.py` to check
thinking-mode prompt rendering offline (no network, no weights).

| File | Source repository | License (repo front matter) |
|---|---|---|
| `qwen3.5-0.8b.jinja` | `Qwen/Qwen3.5-0.8B` | Apache-2.0 |
| `qwen3.5-9b.jinja` | `Qwen/Qwen3.5-9B` | Apache-2.0 |
| `qwen3.8-27b.jinja` | `Qwen/Qwen3.8-27B` | Apache-2.0 |
| `gemma-4-31b-it.jinja` | `google/gemma-4-31B-it` | Apache-2.0 (license link: https://ai.google.dev/gemma/docs/gemma_4_license) |

Copied December 2026. If a model repo updates its template, refresh the copy
and re-run the test: the thinking-mode assertions depend on the exact
template text.
