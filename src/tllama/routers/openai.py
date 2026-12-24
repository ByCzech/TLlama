from functools import partial

from fastapi import APIRouter, HTTPException, Request, Response
from tllama.schemas.openai import ChatCompletionRequest, CompletionRequest
from tllama.backend import model_manager
from tllama.native_routes import serve_native
from tllama.native_requests import prepare_openai_chat
from tllama.schemas.responses import ResponsesRequest
from tllama.native_responses import ResponsesReply, chat_request
from tllama.schemas.embeddings import OpenAIEmbeddingRequest
from tllama.native_embeddings import embedding_response
from tllama.schemas.decision import DecisionRequest
from tllama.native_decision import decision_response
from tllama.native_audio import speech_response, transcription_response

router = APIRouter(prefix="/v1", tags=["OpenAI API"])


def _model_object(model):
    return {"id": model["id"], "object": "model", "created": model["mtime"],
            "owned_by": "local-ai"}


@router.get("/models")
async def list_models_openai():
    local_models = await model_manager.list_local_models()
    return {"object": "list", "data": [_model_object(model) for model in local_models]}


@router.get("/models/{model:path}")
async def retrieve_model_openai(model: str):
    # Use the same inventory and visibility rules as the public list.
    for item in await model_manager.list_local_models():
        if item["id"] == model:
            return _model_object(item)
    raise HTTPException(404, f"Model '{model}' not found")


@router.post("/completions")
async def completions(request: CompletionRequest, http_request: Request):
    return await serve_native(model_manager, request, api="openai", kind="completion", http_request=http_request)


@router.post("/responses")
async def responses(request: ResponsesRequest, http_request: Request):
    try:
        chat = chat_request(request)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return await serve_native(model_manager, chat, api="openai", http_request=http_request,
                              reply=ResponsesReply(request), input_truncate=request.truncation == "auto",
                              chat_builder=partial(prepare_openai_chat, think_override=request.think))


@router.post("/chat/completions")
async def chat_completions(request: ChatCompletionRequest, http_request: Request):
    return await serve_native(model_manager, request, api="openai", http_request=http_request)


@router.post('/embeddings')
async def embeddings(request: OpenAIEmbeddingRequest, http_request: Request):
    return await embedding_response(http_request, model_manager, request, api='openai')


@router.post('/audio/transcriptions')
async def transcriptions(http_request: Request):
    return await transcription_response(http_request, model_manager)


@router.post('/audio/speech', response_class=Response)
async def speech(http_request: Request):
    return await speech_response(http_request, model_manager)


@router.post('/systemone', tags=['Decision API extension'], openapi_extra={
    'requestBody': {'required': True, 'content': {'application/json': {'schema': DecisionRequest.model_json_schema()}}},
})
async def systemone(http_request: Request):
    """Native-compatible text Decision extension; not a standard OpenAI method."""
    return await decision_response(http_request, model_manager)
