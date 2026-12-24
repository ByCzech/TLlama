"""Shared warn/strict policy, feature audit boundaries and real worker startup."""

from dataclasses import replace
import json
import logging
from pathlib import Path

import pytest

from tllama.decision_contract import SUPPORTED_DECISION_RUNTIME_FINGERPRINTS
from tllama.runtime_fingerprint import evaluate_runtime_fingerprint, RuntimeFingerprintMismatch
from tllama.worker import WorkerStartupError
from tllama.worker_config import WorkerLaunchSpec, RUNTIME_FINGERPRINT, SUPPORTED_RUNTIME_FINGERPRINTS
from test_native_worker import factory, records
from test_native_memory_api import payload


BUILD = 'b99999-deadbeef'
LEGACY_DECISION_BUILD = 'b11552-3144c167ef'
MODES = ['generation', 'embedding', 'laya', 'nimble', 'clef']


def launch(mode, **kwargs):
    return WorkerLaunchSpec(model=Path('/models/a.gguf'), device='none',
        embedding=mode == 'embedding', decision_type=mode if mode in MODES[2:] else None, **kwargs)


@pytest.mark.parametrize('policy', ['warn', 'strict'])
def test_matching_runtime_is_silent(policy, caplog):
    assert evaluate_runtime_fingerprint(BUILD, expected_fingerprints={BUILD}, policy=policy)
    assert not caplog.records


@pytest.mark.parametrize('observed', [None, '', 'unknown-build'])
def test_unknown_runtime_warns_or_refuses_with_the_same_identity_evidence(observed, caplog):
    with caplog.at_level(logging.WARNING):
        assert not evaluate_runtime_fingerprint(observed, expected_fingerprints={BUILD},
                                                policy='warn', context='test operation')
    assert len(caplog.records) == 1
    assert 'Unverified native runtime fingerprint' in caplog.text and BUILD in caplog.text
    assert 'test operation' in caplog.text
    with pytest.raises(RuntimeFingerprintMismatch, match='Unsupported runtime fingerprint'):
        evaluate_runtime_fingerprint(observed, expected_fingerprints={BUILD}, policy='strict')


@pytest.mark.parametrize('expected,policy', [([], 'warn'), ([None], 'warn'), ([' '], 'strict'),
    (['a\0b'], 'strict'), ([' a '], 'warn'), ('build', 'warn'), (['build'], 'ignore')])
def test_invalid_policy_inputs_fail_without_warning(expected, policy, caplog):
    with pytest.raises(ValueError):
        evaluate_runtime_fingerprint('build', expected_fingerprints=expected, policy=policy)
    assert not caplog.records


@pytest.mark.parametrize('mode', MODES)
def test_explicit_pin_overrides_only_this_launch_in_every_mode(mode):
    original = launch(mode)
    expected = SUPPORTED_DECISION_RUNTIME_FINGERPRINTS if mode in MODES[2:] else SUPPORTED_RUNTIME_FINGERPRINTS
    assert original.accepted_runtime_fingerprints == expected
    # Also exercise pinning to the default build: no magic-default sentinel.
    for fingerprint in (BUILD, RUNTIME_FINGERPRINT):
        pinned = replace(original, expected_runtime_fingerprint=fingerprint, version_policy='strict')
        assert pinned.accepted_runtime_fingerprints == {fingerprint}
        assert original.accepted_runtime_fingerprints == expected
    assert BUILD not in SUPPORTED_RUNTIME_FINGERPRINTS | SUPPORTED_DECISION_RUNTIME_FINGERPRINTS


@pytest.mark.parametrize('value', ['', ' ', ' build', 'build ', 'a\0b', 1, False])
def test_invalid_explicit_pin_is_rejected(value):
    with pytest.raises(ValueError, match='expected_runtime_fingerprint'):
        launch('generation', expected_runtime_fingerprint=value)


@pytest.mark.parametrize('factory', ['tcp'], indirect=True)
@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('policy', ['warn', 'strict'])
async def test_real_worker_unknown_build_respects_the_same_policy(factory, mode, policy, caplog):
    env = {'STUB_BUILD': BUILD}
    if mode in MODES[2:]:
        env.update(STUB_DECISION='normal', STUB_DECISION_KIND=mode)
    worker, root = factory(embedding=mode == 'embedding',
        decision_type=mode if mode in MODES[2:] else None,
        version_policy=policy, environment=env, memory_source='log')
    if policy == 'strict':
        with pytest.raises(WorkerStartupError, match='Unsupported runtime fingerprint'):
            await worker.start()
        assert not worker.runtime_directory.exists() and worker.process.returncode is not None
        assert not any(r['path'] in {'/v1/systemone', '/v1/chat/completions', '/embeddings'}
                       for r in records(root, 'requests'))
    else:
        with caplog.at_level(logging.WARNING):
            async with worker:
                assert worker.runtime_fingerprint == BUILD
                if mode in MODES[2:]:
                    result = await worker.decision({'state': 'charged twice', 'questions': {
                        'q': {'type': 'noul', 'instructions': 'Is the customer angry?'}}})
                    assert result['answers']
                else:
                    assert await worker.tokenize('same worker stays usable')
        assert 'Unverified native runtime fingerprint' in caplog.text


@pytest.mark.parametrize('factory', ['tcp'], indirect=True)
@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('observed,accepted', [(BUILD, True), (LEGACY_DECISION_BUILD, False), (None, False)])
async def test_real_worker_strict_exact_pin_precedes_all_feature_requests(factory, mode, observed, accepted):
    env = {'STUB_BUILD': observed or BUILD}
    if mode in MODES[2:]:
        env.update(STUB_DECISION='normal', STUB_DECISION_KIND=mode)
    worker, root = factory('missing-build' if observed is None else 'normal', environment=env,
        embedding=mode == 'embedding', decision_type=mode if mode in MODES[2:] else None,
        expected_runtime_fingerprint=BUILD, version_policy='strict', memory_source='log')
    if accepted:
        async with worker:
            assert worker.runtime_fingerprint == BUILD
    else:
        with pytest.raises(WorkerStartupError, match='Unsupported runtime fingerprint'):
            await worker.start()
        assert worker.process.returncode is not None and not worker.runtime_directory.exists()
        assert not any(r['path'] in {'/v1/systemone', '/v1/chat/completions', '/embeddings'}
                       for r in records(root, 'requests'))


@pytest.mark.parametrize('factory', ['tcp'], indirect=True)
@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('observed', ['b12774-6f45615ca8', 'b12774-c29915854a',
                                      'b12359-2e8332459a', 'b12359-924e776a15',
                                      'b12359-e148b6dbe6', 'b12359-c0819bbbae',
                                      'b11850-0e9433bfd3', LEGACY_DECISION_BUILD])
async def test_reviewed_and_legacy_builds_start_without_warning_under_strict(factory, mode, observed, caplog):
    env = {'STUB_BUILD': observed}
    if mode in MODES[2:]:
        env.update(STUB_DECISION='normal', STUB_DECISION_KIND=mode)
    worker, root = factory(embedding=mode == 'embedding',
        decision_type=mode if mode in MODES[2:] else None,
        version_policy='strict', environment=env, memory_source='log')
    with caplog.at_level(logging.WARNING):
        async with worker:
            if mode in MODES[2:]:
                result = await worker.decision({'state': 'charged twice', 'questions': {
                    'q': {'type': 'noul', 'instructions': 'Is the customer angry?'}}})
                assert result['answers']
            else:
                assert await worker.tokenize('reviewed runtime remains usable')
    assert not any('runtime fingerprint' in r.getMessage() for r in caplog.records)
    assert worker.process.returncode is not None and not worker.runtime_directory.exists()


@pytest.mark.parametrize('factory', ['tcp'], indirect=True)
@pytest.mark.parametrize('mode', MODES)
async def test_reviewed_identity_does_not_bypass_live_protocol_checks(factory, mode):
    env = {'STUB_BUILD': RUNTIME_FINGERPRINT}
    if mode in MODES[2:]:
        env.update(STUB_DECISION='no-decisions', STUB_DECISION_KIND=mode)
    worker, root = factory('normal' if mode in MODES[2:] else 'wrong-alias',
        embedding=mode == 'embedding', decision_type=mode if mode in MODES[2:] else None,
        version_policy='strict', environment=env)
    with pytest.raises(WorkerStartupError):
        await worker.start()
    assert worker.process.returncode is not None and not worker.runtime_directory.exists()
    assert not any(r['path'] in {'/v1/systemone', '/v1/chat/completions', '/embeddings'}
                   for r in records(root, 'requests'))


@pytest.mark.parametrize('mode', MODES[2:])
@pytest.mark.parametrize('observed', ['b11552-ec2797836f', 'b11552-d1570abd3d', 'b13368-e9b506b2f2', 'b13368-74d45976d0'])
def test_general_runtime_evidence_does_not_admit_an_unaudited_decision_build(mode, observed):
    assert observed in SUPPORTED_RUNTIME_FINGERPRINTS
    with pytest.raises(RuntimeFingerprintMismatch):
        evaluate_runtime_fingerprint(observed, expected_fingerprints=launch(mode).accepted_runtime_fingerprints,
                                     policy='strict')


@pytest.mark.parametrize('factory', ['tcp'], indirect=True)
@pytest.mark.parametrize('mode', ['generation', 'embedding'])
@pytest.mark.parametrize('observed', [
    'b12359-c0819bbbae', 'b12359-e148b6dbe6', 'b12359-924e776a15',
    'b12359-2e8332459a', 'b12774-c29915854a', 'b12774-6f45615ca8', 'b13368-e9b506b2f2', 'b13368-74d45976d0',
])
async def test_exact_memory_api_is_used_without_certifying_legacy_logs(factory, payload, observed, mode):
    worker, root = factory(embedding=mode == 'embedding', version_policy='strict', memory_source='native',
                           environment={'STUB_BUILD': observed})
    payload['runtime_fingerprint'] = observed
    (root / 'memory-report').write_text(json.dumps(payload))
    async with worker:
        await worker.refresh_memory()
        memory = worker.memory_snapshot()
        assert memory['source'] == 'native_memory_api'
        assert memory['measurement']['report']['runtime_fingerprint'] == observed
        assert memory['measurement']['totals']['allocated_bytes'] == 1350
        assert worker.memory.snapshot()['runtime_verified'] is False
    assert worker.process.returncode is not None and not worker.runtime_directory.exists()


@pytest.mark.parametrize('observed', ['b12359-16c265ed33', 'b12359-2e4a8f8004',
                                      'b12359-924e776a16', 'b12359-2e8332459b', 'b12359-*',
                                      'b12774-1715275226', 'b12774-4840676ee7', 'b12774-c29915854b',
                                      'b13368-016a30c0c6', 'b13368-e9b506b2f3', 'b13368-74d45976d1'])
@pytest.mark.parametrize('mode', MODES)
def test_rewritten_preparation_and_unreviewed_same_number_builds_are_not_admitted(mode, observed):
    with pytest.raises(RuntimeFingerprintMismatch):
        evaluate_runtime_fingerprint(observed,
            expected_fingerprints=launch(mode).accepted_runtime_fingerprints, policy='strict')
