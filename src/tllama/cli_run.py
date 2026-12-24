"""Model-mode dispatch and conversation ownership, independent of terminal UI."""

from contextlib import aclosing
from dataclasses import dataclass, field
import argparse
import json
import math
import sys
import time

from tllama.client import ClientError
from tllama.client_config import DEFAULT_SESSION_MAX_FILE_MIB, DEFAULT_IMAGE_MAX_FILE_MIB
from tllama.cli_status import WaitStatus
from tllama.cli_reply import ReplyText
from tllama.cli_metrics import statistics


def load_json(text):
    def finite(value):
        raise ValueError('JSON numbers must be finite')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError('JSON numbers must be finite')
        return result
    return json.loads(text, parse_constant=finite, parse_float=number, object_pairs_hook=unique)


def option(text):
    name, sep, value = text.partition('=')
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError('use KEY=VALUE, e.g. num_ctx=32768; VALUE uses JSON syntax')
    try:
        return name, load_json(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def response_format(text):
    if text == 'json':
        return text
    try:
        value = load_json(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('format must be json or a JSON schema object')


def think_value(text):
    return {'true': True, 'false': False}.get(text.lower(), text)


def add_run_options(parser):
    parser.add_argument('model')
    parser.add_argument('--history', dest='history_enabled', action=argparse.BooleanOptionalAction,
                        default=argparse.SUPPRESS, help='Persist REPL input history (default); --no-history keeps it in memory.')
    parser.add_argument('--clear-history', action='store_true', help='Clear this server/model input history before opening the REPL.')
    parser.add_argument('prompt', nargs='*', help='Prompt text (stdin is prepended when piped).')
    parser.add_argument('--image', action='append', default=[], metavar='FILE',
                        help='Attach a client-local image to the next prompt; repeatable. Requires a vision completion model.')
    parser.add_argument('--system', help='Session system prompt; does not change the model definition.')
    parser.add_argument('--option', action='append', type=option, default=[], metavar='KEY=VALUE',
                        help='Set a request option before loading; repeatable. VALUE uses JSON syntax, '
                             'e.g. num_ctx=32768, num_parallel=2 or temperature=0.7.')
    parser.add_argument('--think', type=think_value, help='true, false, or a server-supported reasoning level.')
    parser.add_argument('--format', type=response_format, help='json or a JSON schema object.')
    parser.add_argument('--keep-alive', help='Server model residence duration, e.g. 5m or 0.')
    parser.add_argument('--hide-thinking', action='store_true', default=argparse.SUPPRESS,
                        help='Hide reasoning text; does not disable thinking.')
    parser.add_argument('--show-thinking', dest='hide_thinking', action='store_false', default=argparse.SUPPRESS,
                        help='Show reasoning text, overriding the client display preference.')
    parser.add_argument('--verbose', '-v', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                        help='Enable/disable measured timings and token statistics on stderr.')


@dataclass
class RunSession:
    model: str
    mode: str
    controls: dict = field(default_factory=dict)
    system: str | None = None
    messages: list = field(default_factory=list)
    as_json: bool = False
    hide_thinking: bool = False
    verbose: bool = False
    history_enabled: bool = True
    clear_history: bool = False
    notifier: object = field(default=None, repr=False, compare=False)
    vision: bool = False
    pending_images: list = field(default_factory=list, repr=False)
    session_max_file_mib: int = DEFAULT_SESSION_MAX_FILE_MIB
    image_max_file_mib: int = DEFAULT_IMAGE_MAX_FILE_MIB

    @classmethod
    async def create(cls, client, args, *, notifier=None):
        from tllama.cli import _wait_for_model_info
        info = await _wait_for_model_info(client.show(args.model), notice=not getattr(args, 'json', False))
        capabilities = info.get('capabilities')
        if not isinstance(capabilities, list) or any(not isinstance(c, str) for c in capabilities):
            raise ClientError('Model information is missing its capabilities array.')
        modes = set(capabilities) & {'completion', 'embedding', 'decision'}
        if len(modes) != 1:
            raise ClientError('Model must advertise exactly one supported mode: completion, embedding, or decision.')
        controls = {key: value for key, value in (
            ('options', dict(args.option) or None), ('think', args.think),
            ('format', args.format), ('keep_alive', args.keep_alive)) if value is not None}
        mode = modes.pop()
        if mode != 'completion' and (args.system is not None or set(controls) & {'think', 'format'}):
            raise ClientError('System, thinking and format controls require a completion model.')
        if mode == 'decision' and controls:
            raise ClientError('Decision models do not accept generation or residence controls.')
        session = cls(args.model, mode, controls, args.system, as_json=getattr(args, 'json', False),
                   hide_thinking=mode == 'completion' and getattr(args, 'hide_thinking', False),
                   verbose=getattr(args, 'verbose', False),
                   history_enabled=getattr(args, 'history_enabled', True),
                   clear_history=getattr(args, 'clear_history', False), notifier=notifier,
                   vision='vision' in capabilities,
                   session_max_file_mib=getattr(args, 'session_max_file_mib', DEFAULT_SESSION_MAX_FILE_MIB),
                   image_max_file_mib=getattr(args, 'image_max_file_mib', DEFAULT_IMAGE_MAX_FILE_MIB))
        for path in getattr(args, 'image', []):
            session.attach_image(path)
        return session

    def attach_image(self, path):
        from tllama.cli_images import read_image
        if self.mode != 'completion' or not self.vision:
            raise ClientError('Image attachments require a completion model advertising vision; check its projector configuration.')
        self.pending_images.append(read_image(path, max_file_mib=self.image_max_file_mib))

    async def submit(self, client, text):
        started = time.perf_counter()
        if self.mode == 'embedding':
            async with WaitStatus('Waiting for response…', enabled=not self.as_json):
                data = await client.embed(self.model, text, **self.controls)
            print(json.dumps(data, ensure_ascii=False), flush=True)
            self._statistics(data, started)
            self._notify('response_finished')
            return
        if self.mode == 'decision':
            try:
                payload = load_json(text)
            except ValueError as exc:
                raise ClientError(f'Decision input must be JSON: {exc}') from None
            if not isinstance(payload, dict) or set(payload) != {'state', 'questions'}:
                raise ClientError('Decision input must be an object with exactly state and questions.')
            async with WaitStatus('Waiting for response…', enabled=not self.as_json):
                data = await client.decision(self.model, payload['state'], payload['questions'])
            print(json.dumps(data, ensure_ascii=False), flush=True)
            self._statistics(data, started)
            self._notify('response_finished')
            return
        user = {'role': 'user', 'content': text}
        if self.pending_images:
            user['images'] = [image.data for image in self.pending_images]
        request = ([{'role': 'system', 'content': self.system}] if self.system is not None else [])
        request += self.messages + [user]
        reply = {'role': 'assistant', 'content': ''}
        renderer = ReplyText()
        terminal = None
        first_text = None
        try:
            async with WaitStatus('Waiting for response…', enabled=not self.as_json) as status, \
                    aclosing(client.chat(self.model, request, **self.controls)) as stream:
                async for data in stream:
                    message = data['message']
                    if first_text is None and (message.get('content') or message.get('thinking')):
                        first_text = time.perf_counter() - started
                    if data['done']:
                        terminal = data
                    for key in ('content', 'thinking'):
                        if key in message:
                            reply[key] = reply.get(key, '') + message[key]
                    if message.get('tool_calls'):
                        reply.setdefault('tool_calls', []).extend(message['tool_calls'])
                    if self.as_json:
                        print(json.dumps(data, ensure_ascii=False), flush=True)
                    else:
                        if (message.get('content') or message.get('tool_calls')
                                or message.get('thinking') and not self.hide_thinking or data['done']):
                            status.stop()
                        if message.get('thinking') and not self.hide_thinking:
                            renderer.thinking(message['thinking'])
                        renderer.answer(message.get('content', ''))
                        renderer.tools(message.get('tool_calls'))
        finally:
            renderer.close()
        # Commit only a completed turn. Failed/cancelled replies must not
        # silently become context for the next interactive request.
        self.messages.extend([user, reply])
        self.pending_images.clear()
        self._statistics(terminal or {}, started, first_text=first_text)
        self._notify('response_finished')

    def _notify(self, event):
        if self.notifier is not None:
            self.notifier.notify(event)

    def _statistics(self, data, started, *, first_text=None):
        if self.verbose:
            print('\n' + statistics(data, elapsed=time.perf_counter() - started, first_text=first_text),
                  file=sys.stderr, flush=True)

    async def preload(self, client):
        started = time.perf_counter()
        async with WaitStatus('Loading model…', enabled=not self.as_json):
            loaded = await client.preload(self.model, options=self.controls.get('options'),
                                           keep_alive=self.controls.get('keep_alive'))
        if not loaded and not self.as_json:
            print('Preload not retained (keep_alive=0); the model will load on request.', file=sys.stderr)
        if self.verbose:
            from tllama.cli_locale import number_text
            print(f'Preload request: {number_text(time.perf_counter() - started, 3)} s'
                  + ('' if loaded else ' (not retained)'), file=sys.stderr, flush=True)
        if loaded:
            self._notify('model_ready')


async def run(client, args, *, notifier=None):
    if notifier is None:
        from tllama.client_notifications import BellNotifier
        notifier = BellNotifier.from_args(args)
    text = ' '.join(args.prompt) if args.prompt else None
    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        text = piped + ('\n\n' + text if text is not None else '')
    if text is None:
        from tllama.cli_repl import repl
        session = await RunSession.create(client, args, notifier=notifier)
        await session.preload(client)
        return await repl(client, session)
    session = await RunSession.create(client, args, notifier=notifier)
    await session.submit(client, text)
    return 0
