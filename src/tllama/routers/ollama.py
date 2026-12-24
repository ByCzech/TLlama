import asyncio
import json
from typing import Annotated, Literal

from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Query, Request, Response
from starlette.requests import ClientDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
from tllama.schemas.ollama import OllamaChatRequest, OllamaGenerateRequest
from tllama.backend import model_manager, HF_LOOKUP_MISSING, PullProgress
from tllama.version import get_version as get_tllama_version
from tllama.helpers.runner import RUNNER, validate_runner
from tllama.helpers.common import format_ollama_parameters
from tllama.helpers.reasoning_split import detect_reasoning_format
from tllama.helpers.show_diagnostics import chat_diagnostics
from tllama.helpers.thinking import thinking_profile
from tllama.helpers.tool_capability import template_accepts_tools
from tllama.native_routes import serve_native
from tllama.drm_residency import observe_workers
from tllama.native_reporting import ollama_processes
from tllama.errors import ollama_stream_error_line
from tllama.embedding_contract import embedding_capable
from tllama.decision_contract import has_decision_head, decision_capable
from tllama.native_embeddings import embedding_response
from tllama.schemas.embeddings import OllamaEmbedRequest, OllamaLegacyEmbeddingRequest
from tllama.schemas.model_management import CopyRequest, CreateRequest, StructuredCreateRequest, DeleteRequest, ShowRequest, PullRequest
from tllama.model_definitions import copy_definition, create_definition
from tllama.structured_create import create_structured_definition
from tllama.model_management_errors import CREATE_HINT, PULL_HINT, with_contract_hint
from tllama.residency import _settle_owned
from tllama.model_uploads import has_blob as repository_has_blob, receive_blob

router = APIRouter(
    prefix="/api",
    tags=["Ollama API"]
)

# How often the pull stream reports download progress to the client.
# Ollama updates its progress bar far more often than this; a request every
# few hundred milliseconds is plenty for a status line and keeps the ndjson
# stream from being dominated by progress noise.
_PULL_PROGRESS_INTERVAL_SECONDS = 0.5


def _validate_runner(value) -> None:
    validate_runner(
        value, ignore_unsupported=model_manager.config.ignore_unsupported_runner
    )


@router.head("/version")
@router.get("/version")
async def get_version():
    return {"version": get_tllama_version()}


@router.head("/tags")
@router.get("/tags")
async def list_models_ollama(
        model_type: Annotated[Literal['main', 'mmproj', 'draft', 'all'], Query(alias='type')] = 'main'):
    local_models = (await model_manager.list_local_models_with_metadata() if model_type == 'main'
                    else await model_manager.list_local_models_with_metadata(model_type))

    formatted_models = []
    for m in local_models:
        family = m.get("arch", "unknown")

        formatted_models.append({
            "name": f"{m['id']}",
            "model": f"{m['id']}",
            "modified_at": datetime.fromtimestamp(m["mtime"], timezone.utc).isoformat(),
            "size": m["size"],
            "digest": m.get("digest", ""),
            "model_definition": {'type': m.get('model_definition', {}).get('type', 'main')},
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": family,
                "families": [family],
                "parameter_size": m.get("parameter_size", "unknown"),
                "quantization_level": m.get("bits", "unknown"),
                "runner": RUNNER,
            }
        })

    return {"models": formatted_models, "server_features": ["repository_helpers"]}


@router.post("/chat")
async def ollama_chat(request: OllamaChatRequest, http_request: Request):
    _validate_runner(request.runner)
    return await serve_native(model_manager, request, api="ollama", http_request=http_request)


@router.post("/generate")
async def ollama_generate(request: OllamaGenerateRequest, http_request: Request):
    _validate_runner(request.runner)
    return await serve_native(model_manager, request, api="ollama", kind="completion", http_request=http_request)


@router.post("/embed")
async def ollama_embed(request: OllamaEmbedRequest, http_request: Request):
    _validate_runner(request.runner)
    return await embedding_response(http_request, model_manager, request, api='ollama')


@router.post("/embeddings")
async def ollama_embeddings(request: OllamaLegacyEmbeddingRequest, http_request: Request):
    _validate_runner(request.runner)
    return await embedding_response(http_request, model_manager, request, api='ollama', legacy=True)


@router.post("/show")
async def show_model_info(request: ShowRequest):
    _validate_runner(request.runner)
    model_name = request.name or request.model or ""
    if not model_name:
        raise HTTPException(status_code=400, detail="Missing model name")

    metadata_info = await model_manager.get_model_metadata(model_name) or {}

    if not metadata_info:
        model_info = model_manager._build_model_file_info(model_name)
        if not model_info:
            raise HTTPException(status_code=404, detail="Model doesn't exist")
        # Header failure does not erase explicit definition modes/templates.
        # This is still metadata-only owned I/O, without a worker operation.
        metadata_info = await _settle_owned(asyncio.create_task(asyncio.to_thread(
            model_manager._model_metadata_overrides, model_name)))
        metadata_info['_template_source'] = 'tllama_toml' if metadata_info.get('template') else 'unknown'
        metadata_info['model_definition'] = model_info.get('model_definition', {'type': 'main', 'artifacts': {}})

    definition_info = metadata_info.get('model_definition', {'type': 'main', 'artifacts': {}})
    artifact_files = (await model_manager.model_component_files(definition_info['artifacts'])
                      if definition_info['artifacts'] else {})
    helper = definition_info['type'] != 'main'
    template = '' if helper else metadata_info.get("template") or ''

    family = metadata_info.get("arch", "unknown")

    # Real Ollama uses this list to tell a client what a model can do, and
    # clients built against it (any bot using the ollama Python client, for
    # instance) act on it directly -- an absent or empty list reads as "this
    # model can't do any of that", including things TLlama actually
    # supports. "completion" holds for generation mode. "thinking" follows a
    # qualified template profile or a recognized reasoning output format.
    #
    # Offline vision is a configured capability, not a model-load probe.
    # Actual inference checks the admitted worker's modalities separately.
    capabilities = ["completion"]
    if template_accepts_tools(metadata_info.get("tool_template", metadata_info.get("template"))):
        capabilities.append("tools")
    if thinking_profile(metadata_info) is not None or detect_reasoning_format(metadata_info) != "none":
        capabilities.append("thinking")
    if metadata_info.get('vision_configured', metadata_info.get('has_projector')) is True:
        capabilities.append('vision')
    if metadata_info.get("embedding_configured") is True:
        capabilities = ["embedding"] if embedding_capable(metadata_info) else []
    if has_decision_head(metadata_info):
        # Text Decision is a separate extension, never a generation capability.
        capabilities = ['decision'] if decision_capable(metadata_info) else []
    if helper:
        capabilities = []
    diagnostics = (chat_diagnostics(metadata_info) if not helper
                   and metadata_info.get('embedding_configured') is not True
                   and not has_decision_head(metadata_info) else {})
    verbose_metadata = (await model_manager.verbose_show_metadata(
        artifact_files, definition_info['type'] if helper else 'llm')
        if request.verbose and artifact_files else {})
    # Ollama's own `show --modelfile` hands back the definition a model
    # was built from, and the workflow that makes it worth having is
    # fetching it, editing it and putting it back. So this is the .toml
    # verbatim, comments and formatting intact, rather than the synthetic
    # FROM/TEMPLATE approximation that used to stand in for it and could
    # not be edited into anything.
    #
    # The fallback is not dead: a file can exist and still be unreadable,
    # and answering with something is better than failing a request that
    # only asked what a model is.
    modelfile = model_manager.read_model_definition(model_name)
    if modelfile is None:
        if helper:
            raise HTTPException(status_code=404, detail="Helper definition no longer exists")
        modelfile = f'FROM {model_name}\nTEMPLATE """{template}"""'

    definition = model_manager._toml_fingerprint_for_reference(model_name)
    modified = ({"modified_at": datetime.fromtimestamp(
        definition['mtime_ns'] / 1_000_000_000, timezone.utc).isoformat()}
        if definition is not None else {})

    voices = (await model_manager.show_resident_voices(model_name, definition, artifact_files)
              if not helper and artifact_files.get('llm') else None)

    license_values = [(metadata_info.get('metadata_raw') or {}).get('general.license'),
                      (metadata_info.get('projector_info') or {}).get('general.license')]
    if not helper and artifact_files.get('draft'):
        license_values.append(await model_manager.show_draft_license(artifact_files))
    licenses = list(dict.fromkeys(value for value in license_values
                                 if isinstance(value, str) and value.strip()))

    return {
        "modelfile": modelfile,
        "system": metadata_info.get("default_system_prompt") or "",
        # GGUF license identifiers, not fetched or synthesized license text.
        "license": '\n'.join(licenses),
        **({'licenses': licenses} if licenses else {}),
        **modified,
        "parameters": '' if helper else format_ollama_parameters(metadata_info),
        "template": template,
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": family,
            "families": [family],
            "parameter_size": metadata_info.get("parameter_size", "unknown"),
            "quantization_level": metadata_info.get("bits", "unknown"),
            "runner": RUNNER,
        },
        # Keep the read-only GGUF fields separate from definition overrides.
        "model_info": metadata_info.get("metadata_raw") or {},
        "projector_info": metadata_info.get("projector_info") or {},
        **verbose_metadata,
        **({"serving_context_length": metadata_info["serving_context_length"]}
           if not helper and "serving_context_length" in metadata_info else {}),
        **({"voices": voices} if voices else {}),
        "capabilities": capabilities,
        "model_definition": definition_info,
        "artifact_files": artifact_files,
        **diagnostics,
    }


@router.get("/ps")
async def list_running_models(detailed: bool = False):
    snapshot = model_manager.native_reporting_snapshot(detailed=detailed)
    residency = await asyncio.to_thread(observe_workers, snapshot) if detailed else None
    return ollama_processes(snapshot, detailed=detailed, residency=residency)


@router.post("/pull")
async def pull_model_ollama(request: PullRequest):
    _validate_runner(request.runner)

    model_ref = (request.model or request.name or "").strip()
    password = (request.password or "").strip()
    stream = request.stream

    if not model_ref:
        raise HTTPException(status_code=400, detail="Missing model name")

    extension = {'model_ext': request.model_ext} if request.model_ext is not None else {}
    try:
        target_info = model_manager.resolve_hf_pull_target(model_ref, **extension)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=with_contract_hint(e, PULL_HINT)) from e

    # Hugging Face uses token auth. For now, allow the password field
    # to act as a token placeholder if provided.
    hf_token = password or None

    # Published sha256 and size, looked up before the transfer. Best effort:
    # when unavailable the digest is simply computed from the file later.
    hf_file_info = await model_manager.fetch_hf_file_info(
        repo_id=target_info["repo_id"],
        filename=target_info["filename"],
        token=hf_token,
    )

    # hf_hub_download creates the whole directory chain implied by the file
    # name before it checks that the file exists, and leaves it behind when
    # the check fails. A reference built from a browser URL therefore litters
    # the model store with empty blob/main and resolve/main trees. Refuse here
    # instead, but only when the repository actually answered.
    if hf_file_info.status == HF_LOOKUP_MISSING:
        raise HTTPException(
            status_code=404,
            detail=(
                f"'{target_info['filename']}' not found in repository "
                f"'{target_info['repo_id']}'. {PULL_HINT}"
            ),
        )

    if stream is False:
        try:
            result = await model_manager.pull_hf_file(
                repo_id=target_info["repo_id"],
                filename=target_info["filename"],
                token=hf_token, file_info=hf_file_info, include_model=True, **extension,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        return JSONResponse({"status": "success", **result})

    async def generate():
        yield json.dumps({"status": "resolving repository"}) + "\n"

        # Seed with what the pre-download lookup already told us (Content-
        # Length only arrives once the transfer itself starts), so the first
        # progress line does not have to wait for that.
        progress = PullProgress(total=hf_file_info.size or 0)

        download_task = asyncio.ensure_future(
            model_manager.pull_hf_file(
                repo_id=target_info["repo_id"],
                filename=target_info["filename"],
                token=hf_token,
                progress=progress, file_info=hf_file_info, include_model=True, **extension,
            )
        )

        try:
            try:
                while True:
                    done, _ = await asyncio.wait(
                        {download_task}, timeout=_PULL_PROGRESS_INTERVAL_SECONDS
                    )

                    yield json.dumps(progress.event()) + "\n"

                    if done:
                        break

                result = await download_task
            except Exception as e:
                yield ollama_stream_error_line(str(e))
                return
        finally:
            # The owned worker joins download/publication before cancellation
            # returns, so shutdown cannot race a late write to the repository.
            if not download_task.done():
                download_task.cancel()
            await asyncio.gather(download_task, return_exceptions=True)

        yield json.dumps({"status": "success", **result}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@router.delete("/delete")
async def delete_model_ollama(request: DeleteRequest):
    model_ref = (request.name or request.model or "").strip()
    if not model_ref:
        raise HTTPException(status_code=400, detail="Missing model name")

    try:
        controls = {'remove_unused_helpers': True} if request.remove_unused_helpers else {}
        result = await model_manager.delete_model(model_ref, **controls)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "status": "success",
        "deleted": result["deleted_path"],
        # Retained for clients predating structured cleanup results.
        "kept_model_file": result["kept_model_file"],
        "cleanup": result["cleanup"],
    }


@router.post('/copy')
async def copy_model(request: CopyRequest):
    helpers = {role: getattr(request, role) for role in ('mmproj', 'draft') if role in request.model_fields_set}
    try:
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(
            copy_definition, model_manager, request.source, request.destination, force=request.force, **helpers)))
    except FileExistsError as exc:
        raise HTTPException(409, 'Destination already exists; use force to replace it.') from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.head('/blobs/{digest}')
async def has_blob(digest: str):
    try:
        found = await _settle_owned(asyncio.create_task(asyncio.to_thread(
            repository_has_blob, model_manager, digest)))
        return Response(status_code=200 if found else 404)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post('/blobs/{digest}', status_code=201)
async def upload_blob(digest: str, request: Request):
    media = request.headers.get('content-type', '').split(';', 1)[0].lower()
    if media != 'application/octet-stream':
        raise HTTPException(415, 'GGUF uploads require application/octet-stream.')
    try:
        await receive_blob(model_manager, digest, request)
    except (ValueError, ClientDisconnect) as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(status_code=201)


@router.post('/create')
async def create_model(request: CreateRequest | StructuredCreateRequest):
    try:
        if isinstance(request, StructuredCreateRequest):
            result = await _settle_owned(asyncio.create_task(asyncio.to_thread(
                create_structured_definition, model_manager, request)))
            if request.stream:
                return StreamingResponse(iter([json.dumps(result, ensure_ascii=False) + '\n']),
                                         media_type='application/x-ndjson')
            return result
        return await _settle_owned(asyncio.create_task(asyncio.to_thread(
            create_definition, model_manager, request.model, request.definition, request.uploads,
            force=request.force, dry_run=request.dry_run, parameters=request.parameters)))
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, with_contract_hint(exc, CREATE_HINT)) from exc
