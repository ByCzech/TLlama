from fastapi import APIRouter, Request, Response
from tllama.schemas.openai import ChatCompletionRequest
from tllama.backend import model_manager
from tllama.native_routes import serve_native
from tllama.schemas.embeddings import OpenAIEmbeddingRequest
from tllama.native_embeddings import embedding_response
from tllama.schemas.decision import DecisionRequest
from tllama.native_decision import decision_response
from tllama.native_audio import speech_response, transcription_response

router = APIRouter(prefix="/v1", tags=["OpenAI API"])


@router.get("/models")
async def list_models_openai():
    local_models = await model_manager.list_local_models()

    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "created": m["mtime"],
                "owned_by": "local-ai"
            } for m in local_models
        ]
    }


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
