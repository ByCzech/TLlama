# Thinking controls

Ollama chat/generate `think`, OpenAI chat `reasoning_effort` /
`reasoning.effort`, and Responses `think` / `reasoning.effort` use a shared resolver. These request-level controls are
separate from assistant `message.reasoning` history and the output parser.

## Use thinking controls

| Control | Effect |
| --- | --- |
| Thinking (`--think`, Ollama `think`) | Ask the model to enable or disable reasoning, or select a supported level. Omit the control to use the model's default. |
| Reasoning effort (OpenAI `reasoning.effort` or `reasoning_effort`) | Select a model-supported level. Names and the ability to disable thinking depend on the effective template and backend. |
| Reasoning budget (TLlama `options.reasoning_budget_tokens`) | Limit thinking tokens on requests handled by native chat with recognized reasoning boundaries. This is separate from the total output token limit. |
| Reasoning display (`--hide-thinking`, `--show-thinking`) | Control whether the client prints reasoning text on stderr. The request, stored conversation and JSON events retain their reasoning fields. |

Start a session or make a single request using the chosen control:

```sh
tllama run MODEL --think true
tllama run MODEL --think false 'Give me the short answer.'
tllama run MODEL --think low --hide-thinking 'Explain this result.'
tllama run MODEL --option reasoning_budget_tokens=256 'Explain this result.'
```

At the interactive prompt, `/set think false`, `/set think true` and
`/set think low` affect the next turn. Use
`/set parameter reasoning_budget_tokens 256` for a token budget and
`/show parameters` to inspect session overrides. Use
`tllama show MODEL --json` to see the server's model metadata. Where TLlama
qualifies a thinking profile, the response exposes `thinking.values` and
`thinking.default`. See [the qualified profiles](#qualified-versus-unknown-contracts)
for examples of model-specific fallback.

For the default terminal display, set `hide_thinking = true` in the
`[display]` table of client TOML. Select `--show-thinking` for an individual
run. The interactive `/set think` command controls generation.

Ollama-compatible chat accepts the thinking selector and TLlama's request budget:

```sh
curl -sS http://127.0.0.1:54800/api/chat -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","messages":[{"role":"user","content":"Explain this result."}],"think":"low","options":{"reasoning_budget_tokens":256},"stream":false}'
```

OpenAI-compatible Chat Completions selects reasoning effort:

```sh
curl -sS http://127.0.0.1:54800/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","messages":[{"role":"user","content":"Explain this result."}],"reasoning_effort":"low","stream":false}'
```

Use a model and a level supported by the selected backend. The budget field
shown above is a TLlama extension to the Ollama-style request.

OpenAI-compatible Responses also accepts the Ollama-style `think` extension:

```sh
curl -sS http://127.0.0.1:54800/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","input":"Explain this result.","think":"low","store":false}'
```

## Selection and warnings

In Responses, explicit boolean or nonempty string `think` takes precedence
over `reasoning.effort`; null and empty strings fall back to the latter.
Conflicting meaningful values produce a warning, and equal qualified aliases
do not.

In Chat Completions, nonempty `reasoning.effort` takes precedence over `reasoning_effort`. Missing,
null, empty and whitespace-only values fall through to the other field. If
both root keys were explicitly supplied and their normalized values differ,
one warning records the values and selected source. Equal qualified aliases
do not warn. `reasoning: {}` does not hide a meaningful flat value. If neither
has a meaningful value, the existing template default remains untouched.

Strings are trimmed and lowercased as in the existing template controls.
`none`/`false` explicitly disable; `true` enables. Wrong types remain request
errors even on the losing side, before admission, load or keep_alive=0 retirement.
No conflict error is introduced. The selected field's later model fallback
never causes selection to switch back to the other request field.

## Qualified versus unknown contracts

Only exact SHA-256 identities of the following templates qualify a closed
contract. Model display names and reasoning markers are not used. GPT-OSS also
requires the GGUF architecture `gpt-oss`; the named levels are a model contract,
not an inference from the template accepting arbitrary strings.

| Template from the pinned native source | Contract | Default | Aliases |
| --- | --- | --- | --- |
| `Qwen-Qwen3-0.6B.jinja` | boolean on/off | on | recognized positive efforts select on |
| `Qwen3.5-4B.jinja` | boolean on/off | on | recognized positive efforts select on |
| Original `Inkling-2-Mini/chat_template.jinja` | off / minimal / low / medium / high / xhigh / max | high (0.9) | true → high; none / false → off |
| `openai-gpt-oss-120b.jinja` with `arch=gpt-oss` | low / medium / high, cannot disable | medium | minimal → low; xhigh / ultra → high |

Supported exact names take precedence over aliases. A value outside a qualified
contract falls back to its actual default with a warning. Attempting to disable
a qualified always-thinking model uses its lowest level with a warning. For the
qualified GPT-OSS contract, `max` therefore falls back to medium; it is not an
alias for high. Reasoning output is never suppressed to pretend thinking is off.

Unknown or edited templates retain the existing backend passthrough, including
custom levels. Absence of a value in incomplete metadata is not evidence of
non-support. No request is rejected merely because our model knowledge lacks
the value. New templates must be qualified before adding another closed profile.
These exact template matches do not claim complete Qwen/GPT-OSS family coverage
or inference-quality/hardware qualification.

The pinned native `/props` supplies template sources, including a tool-use
variant. Its `reasoning_effort_levels` is a render probe over a finite candidate
set; it is not an authoritative exhaustive list of model-trained levels or
evidence of a model's default/ability to disable thinking. It is not used as
a restrictive allowlist.

## Effective templates and unchanged defaults

Chat uses the actual worker template; a named tool template applies only when
tools are used and no explicit TOML template overrides it. Generate uses the
actual model template or the request override. An override or changed template
must qualify independently. Both native chat arguments and the existing local
generate renderer use the same resolver; optional prefill comparison does not
duplicate warnings. Raw generate continues to own its literal prompt and does
not render thinking controls.

Missing/null/empty controls do not inject flags or effort or change model,
sampling, worker, KV, MTP or cache defaults. The parser still separates actual
thinking output even if the model ignores a disable request.

## Sources and reproducible qualification

Fixture templates and their MIT license are copied unchanged from native
commit `c0819bbbaeafa81e506eb83cf1b43f9f6106d307`, tree
`4e951fcb49275d0c70b539d7d5d01525d663c746`, `models/templates/`. Their exact
fingerprints are the private registry in `helpers/thinking.py`; tests exercise
the complete real templates and prove changed bytes invalidate qualification.

GPT-OSS's three levels are documented by the
[OpenAI model card](https://huggingface.co/openai/gpt-oss-120b/blob/88fa8c29c62204ea1fc3cda5718328290d148fbf/README.md).
The pinned template establishes medium as its rendering default. The
[Ollama compatibility documentation](https://docs.ollama.com/api/openai-compatibility)
documents GPT-OSS aliases and lowest-level substitution for none, and the
[thinking documentation](https://docs.ollama.com/capabilities/thinking) documents
default substitution. These online documents were consulted 2026-11-17;
the source/fixture pin, not moving documentation, identifies the qualified bytes.

## Inkling 2 Mini

The original fixture in `tests/fixtures/inkling2-mini/` is pinned to
Thinking Machines revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`,
SHA-256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`.
Its source and Apache-2.0 license are retained alongside it. The same hash was
used in native `.3` parser qualification. Names map to 0, 0.1, 0.2, 0.7, 0.9,
0.99 and 0.99; these are effort prompts, not a change in model loop count.

For this exact template, chat passes effort in `chat_template_kwargs` so
`none` renders effort zero on both reviewed builds. The `.3` runtime erases
the template argument when it processes top-level `reasoning_effort="none"`.
The `.4` runtime preserves that value for templates that advertise it.
Omission leaves the Mini high default untouched. Unknown/edited templates retain
existing passthrough behavior. Actual generated reasoning is never discarded.
See [the recipe](inkling2-mini.md) for the text-only generate limitation; this
profile does not add training-span tags to the local completion renderer.


## Token budget for native chat

Send the integer `options.reasoning_budget_tokens` to `/api/chat`. With a
template whose reasoning boundaries are recognized by the native runtime,
`0` ends reasoning immediately and a positive value caps reasoning tokens.
The request does not reload the model. The same option works for
`/api/generate` when TLlama routes it through native chat, including Inkling
2 Mini with its original template. Raw generation and FIM use a different
native endpoint.

TLlama leaves the worker's startup budget unset. Native chat treats an omitted
option and explicit `-1` as inheritance of the worker default, normally
unlimited. The total output token limit and model context still apply.
