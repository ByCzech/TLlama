"""Pooled semantic output checks independent of a model name or worker process."""

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class EmbeddingContract:
    pooling: int
    dimension: int
    vocab_size: int | None


def embedding_contract(metadata: Mapping, pooling: int = -1) -> EmbeddingContract:
    raw = metadata.get('metadata_raw') or {}
    arch = raw.get('general.architecture')
    if not isinstance(arch, str) or not arch:
        raise ValueError('Embedding output requires known GGUF architecture metadata')
    if raw.get(f'{arch}.decision.type'):
        raise ValueError('Decision-head scores are not semantic embedding vectors')
    if pooling == -1:
        pooling = raw.get(f'{arch}.pooling_type')
    if type(pooling) is not int or pooling not in (1, 2, 3):
        raise ValueError('Semantic embeddings require known mean, CLS or last pooling')
    # Native n_embd_out(): a positive output width overrides the hidden
    # width; absent/zero means use the hidden width. Never infer it from
    # a response or silently ignore a malformed explicit declaration.
    output_width = raw.get(f'{arch}.embedding_length_out', 0)
    if type(output_width) is not int or output_width < 0:
        raise ValueError('Embedding output requires a nonnegative integer GGUF embedding_length_out')
    dimension = output_width or raw.get(f'{arch}.embedding_length')
    if type(dimension) is not int or dimension <= 0:
        raise ValueError('Embedding output requires a known positive GGUF output embedding length')
    vocab_size = (metadata.get('embedding') or {}).get('vocab_size')
    if type(vocab_size) is not int or vocab_size <= 0:
        vocab_size = None
    return EmbeddingContract(pooling, dimension, vocab_size)


def embedding_capable(metadata: Mapping) -> bool:
    # A configured projector does not prevent text embeddings. Public image
    # input remains a separate contract and is not advertised by this flag.
    if metadata.get('embedding_configured') is not True:
        return False
    try:
        embedding_contract(metadata, metadata.get('embedding_pooling_type', -1))
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class EmbeddingDimensionPolicy:
    """The immutable public-output contract, not a native launch parameter."""
    allow_unverified: bool = False
    is_matryoshka: bool | None = None
    matryoshka_dimensions: tuple[int, ...] = ()

    def reduction_status(self, requested: int, full: int) -> str:
        if requested > full or requested < 1:
            raise ValueError(f'dimensions must be between 1 and this model\'s full output ({full})')
        if requested == full:
            return 'full'
        if self.is_matryoshka is False:
            return 'unsupported'
        if self.matryoshka_dimensions:
            return 'supported' if requested in self.matryoshka_dimensions else 'unsupported'
        return 'supported' if self.is_matryoshka is True else 'unknown'


def dimension_declaration(values: Mapping, *, full: int | None = None) -> dict:
    """Validate the explicit HF-style declaration; absence is not false.

    An empty list alone conveys no supported reduced dimensions. A nonempty
    list constrains the flag, and cannot coexist with an explicit false.
    """
    result = {}
    if 'is_matryoshka' in values:
        flag = values['is_matryoshka']
        if type(flag) is not bool:
            raise ValueError('is_matryoshka must be a boolean')
        result['is_matryoshka'] = flag
    if 'matryoshka_dimensions' in values:
        dimensions = values['matryoshka_dimensions']
        if not isinstance(dimensions, list) or any(type(n) is not int or n <= 0
                or full is not None and n > full for n in dimensions):
            raise ValueError('matryoshka_dimensions must be positive integers within the full output dimension')
        if dimensions:
            if result.get('is_matryoshka') is False:
                raise ValueError('is_matryoshka=false conflicts with matryoshka_dimensions')
            result['matryoshka_dimensions'] = sorted(set(dimensions))
    return result


def resolve_dimension_policy(global_allow: bool, model: Mapping) -> EmbeddingDimensionPolicy:
    allow = model.get('allow_unverified_dimensions', global_allow)
    if type(allow) is not bool:
        raise ValueError('allow_unverified_dimensions must be a boolean')
    declared = dimension_declaration(model)
    return EmbeddingDimensionPolicy(allow, declared.get('is_matryoshka'),
                                    tuple(declared.get('matryoshka_dimensions', ())))
