from fastapi import APIRouter, HTTPException, Request

from tllama.backend import model_manager
from tllama.native_anthropic import MessagesReply, chat_request, prepare_messages_chat
from tllama.native_routes import serve_native
from tllama.schemas.anthropic import MessagesInput, MessagesRequest

router = APIRouter(prefix='/v1', tags=['Anthropic API'])


@router.post('/messages')
async def messages(request: MessagesRequest, http_request: Request):
    try:
        chat = chat_request(request)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return await serve_native(model_manager, chat, api='openai', http_request=http_request,
                              reply=MessagesReply(request), chat_builder=prepare_messages_chat)


@router.post('/messages/count_tokens')
async def count_tokens(request: MessagesInput, http_request: Request):
    try:
        chat = chat_request(request)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return await serve_native(model_manager, chat, api='openai', http_request=http_request,
                              chat_builder=prepare_messages_chat, count_tokens=True)
