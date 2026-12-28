"""Shared prompt prefix cache over paged KV blocks.

A prefix entry holds a reference to each cached block instead of copying key and
value, so reusing a shared system prompt only costs pointer handling rather than
a full KV copy, and one hit directly attaches those blocks.

A key per prompt is not enough: keying on the entire prompt places different
continuations inside the key, so two requests sharing a long system prompt or a
few-shot opening will never match -- only an exact byte-for-byte repetition matches.
Keying on block-aligned suffix makes the same mistake even earlier, one block: the
alignment falls *inside* the continuation. So an entry is published under every
intact block boundary it covers, and lookup walks query boundaries from longest to
shortest until it hits an entry. A hit then only attaches the blocks covered by
that boundary, which is why aliasing costs one dict entry per boundary, not a set
of blocks held per boundary.

Because a held prefix pins real KV blocks, the cache is limited by block count as
well as entry count: limiting only by entries would let it grow until the block
pool is exhausted and every subsequent request fails with ``MemoryError``.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace

from inference.kv_cache import PagedKVCache


@dataclass
class PrefixEntry:
    """A cached prompt whose blocks are shared with the paged cache.

    ``blocks`` are the physical block IDs held by this entry (one reference per
    block) and ``length`` is the number of valid tokens they contain. Reused
    sequences point to the same blocks and only copy a block when they write into
    it.
    """

    token_ids: tuple[int, ...]
    blocks: list[int]
    length: int
    hits: int = 0


class PrefixCache:
    """Reusable prompt prefixes published under every intact block boundary.

    Entries whose history no longer starts at position 0 are skipped: sliding
    window eviction drops their first pages, so the remaining blocks no longer
    align with the prompt positions a later hit would assume.

    The owner (inference engine generation lock) serializes mutations with its own
    calls, and the cache also holds a separate re-entrant lock so a lookup racing
    with a store cannot see a half-updated table: an entry evicted between dict
    read and block release hands away blocks that belong to someone else. Lock
    order is generation lock -> prefix lock, never the reverse.
    """

    def __init__(
        self,
        cache: PagedKVCache,
        *,
        enabled: bool = True,
        max_entries: int = 128,
        max_aliases: int = 16,
    ) -> None:
        self.cache = cache
        self.enabled = enabled
        self.max_entries = max_entries
        self.max_aliases = max_aliases
        self.entries: dict[tuple[int, ...], PrefixEntry] = {}
        self.lengths: set[int] = set()
        self._lock = threading.RLock()

    def lookup(self, token_ids: Sequence[int]) -> PrefixEntry | None:
        """Longest stored prefix of ``token_ids``, truncated to its boundary.

        Only stored lengths can match, so this checks different lengths instead of
        every possible prefix (which would re-hash the whole prompt each time). The
        entry is truncated to exactly the matched boundary: a stored entry may be
        longer, and attaching it wholesale would reuse blocks whose key/value do not
        match the caller's tokens past the match point.
        """

        with self._lock:
            if not self.enabled or not self.lengths:
                return None
            for length in sorted(self.lengths, reverse=True):
                if length > len(token_ids):
                    continue
                candidate = self.entries.get(tuple(token_ids[:length]))
                if candidate is not None:
                    candidate.hits += 1
                    return replace(candidate, token_ids=candidate.token_ids[:length], length=length)
            return None

    def store(self, token_ids: Sequence[int], sequence_id: int) -> None:
        """Stores a sequence's blocks as a reusable prefix entry.

        The entry holds one reference per block instead of duplicating dense key and
        value, so a stored prefix costs no extra KV memory and a later hit reuses
        those blocks directly.
        """

        with self._lock:
            if not self.enabled:
                return
            if self.max_entries <= 0:
                return
            block_size = max(1, self.cache.block_size)
            length = (len(token_ids) // block_size) * block_size
            if length <= 0:
                return
            boundaries = self.boundaries(length, block_size)
            if self.cache.retained_start(sequence_id) != 0:
                return
            expected_blocks = length // block_size
            blocks = self.cache.block_table(sequence_id)[:expected_blocks]
            if len(blocks) != expected_blocks:
                return
            self.cache.retain_blocks(blocks)
            entry = PrefixEntry(
                token_ids=tuple(int(token) for token in token_ids[:length]),
                blocks=blocks,
                length=length,
            )
            published = False
            for boundary in boundaries:
                key = entry.token_ids[:boundary]
                if key in self.entries:
                    continue
                self.entries[key] = entry
                published = True
            if not published:
                self.cache.release_blocks(blocks)
                return
            self.lengths.update(boundaries)
            self.evict()

    def boundaries(self, length: int, block_size: int) -> list[int]:
        """Block-aligned prefix lengths worth publishing, longest first.

        A short prompt gets every boundary: each boundary is a dict entry, and having
        enough of them lets the caller share a segment ending midway through a stored
        sequence. A long prompt cannot do that, because the entry count grows with
        context -- so boundaries are thinned logarithmically, keeping alias count
        bounded while spanning the full range.
        """

        count = length // block_size
        if count <= self.max_aliases:
            return list(range(length, 0, -block_size))
        step = -(-count // self.max_aliases)
        return [blocks * block_size for blocks in range(count, 0, -step)][: self.max_aliases]

    def evict(self) -> None:
        """Evicts oldest entries until both limits are satisfied.

        An evicted entry is dropped together with every alias pointing to it, because
        a half-evicted entry would keep a shared block alive with no way to find it.
        """

        limit = self.cache.max_blocks
        budget = None if limit is None else max(1, (limit * 3) // 4)
        with self._lock:
            while self.entries:
                over_count = self.entry_count() > self.max_entries
                over_blocks = budget is not None and self.pinned_blocks() > budget
                if not over_count and not over_blocks:
                    return
                self.drop_oldest()
            self.lengths.clear()

    def drop_oldest(self) -> bool:
        """Drops the oldest entry together with every alias pointing to it."""

        with self._lock:
            key = next(iter(self.entries), None)
            if key is None:
                return False
            entry = self.entries.pop(key)
            for alias in [k for k, value in self.entries.items() if value is entry]:
                del self.entries[alias]
            self.rebuild_lengths()
            self.cache.release_blocks(entry.blocks)
            return True

    def rebuild_lengths(self) -> None:
        with self._lock:
            self.lengths = {len(key) for key in self.entries}

    def entry_count(self) -> int:
        """Number of distinct entries, not aliases published per entry."""

        with self._lock:
            return len({id(entry) for entry in self.entries.values()})

    def pinned_blocks(self) -> int:
        """Distinct blocks pinned by held prefixes.

        Counting per entry counts a physically shared block once per owner, so the
        common "one shared system prompt, many continuations" workload reports block
        counts many times what it actually holds and evicts too early. It must also
        count per *distinct* entry, since an entry is reachable under multiple alias
        keys.
        """

        with self._lock:
            pinned: set[int] = set()
            for entry in {id(value): value for value in self.entries.values()}.values():
                pinned.update(entry.blocks)
            return len(pinned)

    def clear(self) -> None:
        with self._lock:
            for entry in {id(value): value for value in self.entries.values()}.values():
                self.cache.release_blocks(entry.blocks)
            self.entries.clear()
            self.lengths.clear()

    def drop_entries_without_release(self) -> None:
        """Drops every entry without returning blocks to the pool.

        Used after a full KV cache reset (``PagedKVCache.free_all`` /
        ``clear``): refcounts are rebuilt from scratch and all old block IDs have been
        reused, so returning blocks via ``release_blocks`` here would both raise
        ``ValueError`` and touch blocks now owned by another sequence.
        """

        with self._lock:
            self.entries.clear()
            self.lengths.clear()

    def free_blocks_for(self, needed_length: int) -> bool:
        """Evicts held prefixes until ``needed_length`` fits.

        Returns whether enough space was actually reclaimed, so a genuine pool
        exhaustion still raises ``MemoryError`` from the caller instead of being
        reported as reclaimed.
        """

        with self._lock:
            needed = self.cache.blocks_for_length(needed_length)
            while self.entries and self.cache.stats.free_blocks < needed:
                self.drop_oldest()
            self.rebuild_lengths()
            return self.cache.stats.free_blocks >= needed


__all__ = ["PrefixCache", "PrefixEntry"]
