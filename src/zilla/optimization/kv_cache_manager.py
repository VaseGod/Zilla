"""Phase 4 — Neural Garbage Collection (NGC).

Two collaborating policies operate over the KV cache of a long-running agent
session:

  1. KVCacheCompressor — periodically rewrites cold cache regions into a
     compressed representation (e.g., low-rank projection or quantized
     residuals) to reclaim VRAM without losing addressability.

  2. GumbelTopKEvictor  — when reclamation is insufficient, evicts blocks
     stochastically using Gumbel-top-k sampling weighted by an importance
     score. Stochastic eviction avoids the pathological "always evict the
     same thing" failure mode of greedy LRU under skewed attention.

The classes below are interface stubs with deterministic fallbacks so the
rest of the platform can be wired against them before the kernels ship.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class CacheBlock:
    """One KV cache page. ``size_bytes`` is the *uncompressed* footprint."""

    block_id: str
    size_bytes: int
    last_access_ts: float = field(default_factory=time.time)
    hit_count: int = 0
    importance: float = 1.0
    compressed: bool = False
    compression_ratio: float = 1.0  # 1.0 == uncompressed

    @property
    def effective_bytes(self) -> int:
        return int(self.size_bytes / max(self.compression_ratio, 1.0))


# ---------------------------------------------------------------------------
# Compression policy
# ---------------------------------------------------------------------------

@dataclass
class KVCacheCompressor:
    """Compress cold blocks to reclaim VRAM.

    A block is "cold" when it has not been accessed in the last
    ``cold_seconds`` window. Real impl swaps the underlying tensor for a
    low-rank / quantized variant; this stub records the metadata transition.
    """

    cold_seconds: float = 30.0
    target_ratio: float = 4.0

    def compress(self, blocks: Iterable[CacheBlock]) -> list[CacheBlock]:
        now = time.time()
        compressed: list[CacheBlock] = []
        for block in blocks:
            if block.compressed:
                continue
            if (now - block.last_access_ts) >= self.cold_seconds:
                block.compressed = True
                block.compression_ratio = self.target_ratio
                compressed.append(block)
        return compressed


# ---------------------------------------------------------------------------
# Eviction policy
# ---------------------------------------------------------------------------

@dataclass
class GumbelTopKEvictor:
    """Stochastic eviction via Gumbel-top-k over inverse-importance.

    For each block, compute an eviction logit::

        logit_i = -log(importance_i + eps) - log(recency_age_i + eps)

    Then draw Gumbel noise ``g_i ~ -log(-log U(0,1))`` and pick the top-k
    (logit + g) for eviction. This is the standard reparameterization trick
    for sampling without replacement from the Gibbs distribution induced by
    the logits.
    """

    eps: float = 1e-6
    rng: random.Random = field(default_factory=random.Random)

    def select_evictions(
        self,
        blocks: list[CacheBlock],
        k: int,
    ) -> list[CacheBlock]:
        if k <= 0 or not blocks:
            return []
        now = time.time()
        scored: list[tuple[float, CacheBlock]] = []
        for block in blocks:
            recency_age = max(now - block.last_access_ts, self.eps)
            base_logit = -math.log(block.importance + self.eps) - math.log(recency_age + self.eps)
            u = self.rng.random() or self.eps
            gumbel = -math.log(-math.log(u))
            scored.append((base_logit + gumbel, block))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [block for _, block in scored[:k]]


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------

@dataclass
class NGCStats:
    compressed_blocks: int = 0
    evicted_blocks: int = 0
    bytes_reclaimed: int = 0


@dataclass
class NeuralGarbageCollector:
    """Glues compression + eviction behind a single ``collect`` entry point."""

    compressor: KVCacheCompressor = field(default_factory=KVCacheCompressor)
    evictor: GumbelTopKEvictor = field(default_factory=GumbelTopKEvictor)
    vram_high_watermark: int = int(os.getenv("ZILLA_KV_HIGH_WATERMARK", str(20 * 1024**3)))
    vram_low_watermark: int = int(os.getenv("ZILLA_KV_LOW_WATERMARK", str(14 * 1024**3)))

    def current_footprint(self, blocks: Iterable[CacheBlock]) -> int:
        return sum(b.effective_bytes for b in blocks)

    def collect(self, blocks: list[CacheBlock]) -> NGCStats:
        stats = NGCStats()
        if self.current_footprint(blocks) < self.vram_high_watermark:
            return stats

        compressed = self.compressor.compress(blocks)
        stats.compressed_blocks = len(compressed)
        stats.bytes_reclaimed += sum(
            b.size_bytes - b.effective_bytes for b in compressed
        )

        while self.current_footprint(blocks) > self.vram_low_watermark and blocks:
            victims = self.evictor.select_evictions(blocks, k=1)
            if not victims:
                break
            victim = victims[0]
            stats.bytes_reclaimed += victim.effective_bytes
            stats.evicted_blocks += 1
            blocks.remove(victim)
        return stats


__all__ = [
    "CacheBlock",
    "KVCacheCompressor",
    "GumbelTopKEvictor",
    "NeuralGarbageCollector",
    "NGCStats",
]
