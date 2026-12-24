"""Client entry point; importing it never constructs a server."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from typing import Sequence

from tllama.version import get_version

WAIT_NOTICE_AFTER = 2.0


def _positive_timeout(value):
    try:
        number = float(value)
        if math.isfinite(number) and number > 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('timeout must be a finite number greater than zero')


def _client_options(parser):
    # Suppressed subparser defaults preserve flags supplied before the command.
    parser.add_argument('--config', default=argparse.SUPPRESS, metavar='PATH',
                        help='Read only this client TOML file instead of system/user files.')
    parser.add_argument('--host', default=argparse.SUPPRESS,
                        help='Server HTTP(S) address (overrides TLLAMA_HOST; default 127.0.0.1:54800).')
    parser.add_argument('--timeout', type=_positive_timeout, default=argparse.SUPPRESS,
                        help='HTTP inactivity limit in seconds (default: no read limit for list/show/pull/run, otherwise 30; connect at most 10).')
    parser.add_argument('--json', action='store_true', default=argparse.SUPPRESS,
                        help='Print the full server response as JSON.')
    parser.add_argument('--decimal-units', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                        help='Use decimal kB/MB/GB/TB; --no-decimal-units selects binary units (default).')
    parser.add_argument('--bell', action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                        help='Enable/disable configured terminal bell notifications (default: off).')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='tllama',
        description='TLlama HTTP client.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'For command options, run tllama <command> --help.\n'
            '  tllama run --help       Thinking, inference options, and images\n'
            '  tllama pull --help      Hugging Face model downloads\n'
            '  tllama create --help    Local TOML and weight imports\n'
            '\n'
            'For server options, run tllamad --help. See also man tllama.'
        ),
    )
    parser.add_argument('--version', action='version', version=f'tllama {get_version()}')
    _client_options(parser)
    commands = parser.add_subparsers(dest='command')
    for name, aliases, help_text in [
        ('list', ['ls'], 'List models available on the server.'),
        ('show', [], 'Show model information or its definition.'),
        ('ps', [], 'Show resident models and reported memory placement.'),
        ('version', [], 'Show client and server versions.'),
        ('pull', [], 'Download a Hugging Face model through the server.'),
        ('rm', [], 'Delete definitions and reclaim their unused managed weights.'),
        ('stop', [], 'Request unload after active inference leases drain.'),
        ('run', [], 'Run a model with a prompt, stdin, or an interactive session.'),
        ('cp', [], 'Copy a model definition; share existing weight files.'),
        ('create', [], 'Create a model from TOML or an existing local model.'),
    ]:
        command = commands.add_parser(name, aliases=aliases, help=help_text)
        _client_options(command)
        command.set_defaults(operation=name)
        if name == 'list':
            filters = command.add_mutually_exclusive_group()
            filters.add_argument('--all', dest='model_type', action='store_const', const='all',
                                 help='Include main models and standalone helpers.')
            filters.add_argument('--type', dest='model_type', choices=['main', 'mmproj', 'draft'],
                                 help='List only definitions of the requested type.')
        elif name == 'create':
            command.add_argument('model')
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument('--file', '-f', help='Client-side TOML definition path.')
            source.add_argument('--from', dest='source_model', metavar='MODEL', help='Existing model on the daemon.')
            from tllama.cli_run import option
            command.add_argument('--parameter', '--option', action='append', type=option, default=[],
                                 metavar='KEY=VALUE', help='Persist a model parameter (JSON value; repeatable).')
            command.add_argument('--force', action='store_true', help='Replace an existing definition; never replace weights.')
        elif name == 'ps':
            command.add_argument('--detailed', action='store_true', help='Show detailed memory and worker diagnostics.')
        elif name == 'cp':
            command.add_argument('source')
            command.add_argument('destination')
            command.add_argument('--force', action='store_true', help='Replace an existing destination definition.')
            command.add_argument('--mmproj', metavar='NAME', help='Attach/replace a registered projector helper.')
            command.add_argument('--draft', metavar='NAME', help='Attach/replace a registered draft helper.')
        elif name == 'run':
            from tllama.cli_run import add_run_options
            add_run_options(command)
        elif name == 'pull':
            command.add_argument('model', help='Hugging Face path, for example org/repo/file.gguf. '
                                 'For split GGUF, specify the first shard.')
            command.add_argument('--model-ext', metavar='EXT',
                                 help='Append this remote filename extension, including the dot. Use "" for an exact name.')
        elif name == 'stop':
            command.add_argument('model')
        elif name == 'rm':
            command.add_argument('models', nargs='+')
            command.add_argument('--remove-unused-helpers', action='store_true',
                                 help='Also remove attached helper definitions unused by other main models.')
        elif name == 'show':
            command.add_argument('model')
            fields = command.add_mutually_exclusive_group()
            for field in ('modelfile', 'parameters', 'template', 'system', 'license'):
                fields.add_argument('--' + field, dest='field', action='store_const', const=field,
                                    help=f'Print only the {field} text.')
    return parser


async def _wait_for_model_info(awaitable, *, notice):
    if not notice:
        return await awaitable
    task = asyncio.create_task(awaitable)
    try:
        await asyncio.wait({task}, timeout=WAIT_NOTICE_AFTER)
        if not task.done():
            print('Waiting for TLlama to return model information; metadata indexing may take time. Ctrl+C cancels.',
                  file=sys.stderr, flush=True)
        return await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _report_cleanup(data):
    cleanup = data.get('cleanup')
    if not isinstance(cleanup, dict):
        return
    warnings = cleanup.get('warnings')
    if isinstance(warnings, list):
        for warning in warnings:
            if isinstance(warning, str):
                print(f'tllama: {warning}', file=sys.stderr)
    deferred = cleanup.get('deferred_groups')
    if isinstance(deferred, list) and deferred:
        print(f'tllama: physical cleanup deferred for {len(deferred)} group(s)', file=sys.stderr)
    for key, label in (('removed_helpers', 'removed helper'), ('unused_helpers', 'unused helper kept')):
        names = cleanup.get(key)
        if isinstance(names, list):
            for name in names:
                if isinstance(name, str):
                    print(f'tllama: {label}: {name}', file=sys.stderr)


async def _execute(args):
    from tllama.client import ClientError, TLlamaClient
    from tllama.cli_output import models_text, processes_text, show_text
    from tllama.client_notifications import BellNotifier
    notifier = BellNotifier.from_args(args)

    as_json = getattr(args, 'json', False)
    async with TLlamaClient(getattr(args, 'host', None), timeout=getattr(args, 'timeout', None)) as client:
        if args.operation == 'run':
            from tllama.cli_run import run
            return await run(client, args, notifier=notifier)
        if args.operation == 'cp':
            helpers = {role: getattr(args, role) for role in ('mmproj', 'draft') if getattr(args, role) is not None}
            data = await client.copy(args.source, args.destination, force=args.force, **helpers)
            _report_cleanup(data)
            print(json.dumps(data, ensure_ascii=False) if as_json else f'copied: {args.source} -> {args.destination}')
            return 0
        if args.operation == 'create':
            parameters = dict(args.parameter)
            if args.source_model is not None:
                data = await client.create_from_model(args.model, args.source_model, force=args.force,
                                                      parameters=parameters)
            else:
                from tllama.client_import import create_from_file
                data = await create_from_file(client, args.model, args.file, force=args.force, as_json=as_json,
                                              decimal_units=args.decimal_units, parameters=parameters)
            _report_cleanup(data)
            print(json.dumps(data, ensure_ascii=False) if as_json else f'created: {args.model}')
            notifier.notify('create_finished')
            return 0
        if args.operation == 'pull':
            from tllama.cli_pull import pull_progress
            result = await pull_progress(client, args.model, as_json=as_json, decimal_units=args.decimal_units,
                                         model_ext=args.model_ext)
            if not as_json:
                print(f"pulled: {result.get('model') or args.model}")
            notifier.notify('pull_finished')
            return 0
        if args.operation == 'rm':
            failed = False
            for model in args.models:
                try:
                    controls = {'remove_unused_helpers': True} if args.remove_unused_helpers else {}
                    data = await client.remove(model, **controls)
                except ClientError as exc:
                    failed = True
                    print(f'tllama: {model}: {exc}', file=sys.stderr)
                    notifier.notify('error')
                    if as_json:
                        print(json.dumps({'model': model, 'error': str(exc)}, ensure_ascii=False))
                else:
                    _report_cleanup(data)
                    if as_json:
                        print(json.dumps({'model': model, 'response': data}, ensure_ascii=False))
                    else:
                        suffix = ' (weights kept)' if data.get('kept_model_file') else ''
                        print(f'deleted: {model}{suffix}')
            return 1 if failed else 0
        if args.operation == 'stop':
            data = await client.stop(args.model)
            text = f'unload requested: {args.model}'
        elif args.operation == 'list':
            listing = client.list_models(model_type=args.model_type) if args.model_type is not None else client.list_models()
            data = await _wait_for_model_info(listing, notice=not as_json)
            text = '' if as_json else models_text(data, decimal_units=args.decimal_units,
                                                show_type=args.model_type is not None)
        elif args.operation == 'ps':
            data = await client.ps(detailed=True) if args.detailed or not as_json else await client.ps()
            text = '' if as_json else processes_text(data, decimal_units=args.decimal_units, detailed=args.detailed)
        elif args.operation == 'show':
            data = await _wait_for_model_info(client.show(args.model), notice=not as_json)
            text = '' if as_json else show_text(args.model, data, args.field)
        else:
            data = {'client_version': get_version(), 'server_version': await client.version()}
            text = f'tllama client: {data["client_version"]}\ntllama server: {data["server_version"]}'
        if as_json:
            print(json.dumps(data, ensure_ascii=False))
        elif args.operation == 'show' and args.field:
            # Preserve a retrieved definition verbatim, including its final newline.
            sys.stdout.write(text)
        else:
            print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from tllama.cli_locale import configure_locale
    configure_locale()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if getattr(args, 'json', False) and getattr(args, 'field', None):
        parser.error('--json cannot be combined with a show text selector')
    from tllama.client import ClientConfigError, ClientError

    try:
        from tllama.client_config import load_client_config
        config = load_client_config(getattr(args, 'config', None),
                                    {key: getattr(args, key) for key in
                                     ('host', 'timeout', 'decimal_units', 'hide_thinking', 'verbose', 'history_enabled', 'bell')
                                     if hasattr(args, key)})
        args.host, args.timeout = config.host, config.timeout
        args.decimal_units = config.decimal_units
        args.hide_thinking, args.verbose = config.hide_thinking, config.verbose
        args.history_enabled = config.history_enabled
        args.session_max_file_mib = config.session_max_file_mib
        args.image_max_file_mib = config.image_max_file_mib
        args.bell, args.bell_events = config.bell, config.bell_events
        return asyncio.run(_execute(args))
    except ClientConfigError as exc:
        print(f'tllama: {exc}', file=sys.stderr)
        from tllama.client_notifications import BellNotifier
        BellNotifier.from_args(args).notify('error')
        return 2
    except ClientError as exc:
        print(f'tllama: {exc}', file=sys.stderr)
        from tllama.client_notifications import BellNotifier
        BellNotifier.from_args(args).notify('error')
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
