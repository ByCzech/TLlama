"""Bound chat and completion input using the admitted worker's tokenizer and context."""

from dataclasses import replace

from tllama.helpers.vision import content_carries_images
from tllama.audio_input import content_carries_audio
from tllama.worker import WorkerProtocolError


def truncate_completion(tokens, context, keep, *, add_bos=False):
    if len(tokens) < context:
        return tokens
    if context < 5:
        raise ValueError("Context is too small for prompt truncation")
    keep = len(tokens) if keep < 0 else keep
    keep = min(keep + int(add_bos), context - 4)
    limit = context - max((context - keep) // 2, 1)
    return tokens[:keep] + tokens[keep + len(tokens) - limit:]


def effective_slot_context(worker):
    context = (worker.props or {}).get("default_generation_settings", {}).get("n_ctx")
    if type(context) is not int or context < 1:
        raise WorkerProtocolError("Input context control requires the effective native slot context")
    return context


def reject_oversized_input(count, context, *, policy="truncate=false"):
    raise ValueError(f"Input needs {count} tokens; effective context is {context} "
                     f"and must leave room for generation ({policy})")


async def prepare_chat_context(prepared, lease, *, truncate=None, disabled_policy="truncate=false"):
    if prepared.kind != "chat":
        return prepared  # Completion/FIM tokens are bounded by their own preparation.
    if truncate is None and "n_keep" not in prepared.payload:
        return prepared
    body = prepared.body()
    worker = lease.worker
    context = effective_slot_context(worker)
    messages = body["messages"]
    # A rendered text prompt cannot account for the actual media embeddings.
    # Use the native count throughout this operation, including after dropping
    # an old turn that contains the last media part.
    multimodal = any(content_carries_images(message["content"]) or content_carries_audio(message["content"])
                     for message in messages)
    while True:
        if multimodal:
            count = await worker.count_chat_tokens(body)
        else:
            prompt = await worker.render_chat(body)
            count = len(await worker.tokenize(prompt, add_special=True))
        if count < context:
            break
        if truncate is False:
            reject_oversized_input(count, context, policy=disabled_policy)
        # Remove one complete old user turn, including its tool exchanges.
        users = [i for i, message in enumerate(messages) if message["role"] == "user"]
        if len(users) < 2:
            raise ValueError("The latest chat turn and system prompt exceed the effective context")
        first, following = users[:2]
        messages = [message for i, message in enumerate(messages)
                    if not first <= i < following or message["role"] in ("system", "developer")]
        body["messages"] = messages
    return replace(prepared, payload=body)
