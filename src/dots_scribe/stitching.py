"""Speaker diagnostics and ownership of turns in overlapping audio chunks."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Sequence

from dots_scribe.schema import Segment, TranscriptionResult
from dots_scribe.speaker_embeddings import merge_intervals

if TYPE_CHECKING:
    from dots_scribe.long_audio import AudioChunkWindow

Speaker = tuple[int, str]


def concurrent_speakers(
    chunk_id: int, spans: dict[str, list[tuple[float, float]]]
) -> dict[Speaker, set[Speaker]]:
    """Find simultaneous local speakers for diagnostics. Touching turns are disjoint."""
    conflicts: dict[Speaker, set[Speaker]] = {(chunk_id, name): set() for name in spans}
    active: dict[Speaker, float] = {}
    turns = sorted(
        (start, end, (chunk_id, name))
        for name, intervals in spans.items()
        for start, end in merge_intervals(intervals)
    )
    for start, end, key in turns:
        active = {other: stop for other, stop in active.items() if stop > start}
        for other in active:
            conflicts[key].add(other)
            conflicts[other].add(key)
        active[key] = end
    return conflicts


def assign_speakers(
    preferred: dict[Speaker, int],
    conflicts: dict[Speaker, set[Speaker]],
    limit: int | None,
) -> dict[Speaker, str]:
    """Keep acoustic clusters intact. Overlap is a diagnostic, not an identity rule."""
    labels = preferred.copy()
    missing = sorted(conflicts.keys() - labels.keys())
    message = (
        "Long-audio speaker stitching is experimental. Brief or overlapping "
        "turns may affect speaker counts."
    )
    if missing:
        # Without solo speech there is no acoustic basis for choosing a cluster.
        # Only an explicit one-speaker bound determines a unique assignment.
        next_id = max(labels.values(), default=-1) + 1
        if limit == 1:
            only_id = next(iter(labels.values()), 0)
            labels.update(dict.fromkeys(missing, only_id))
        else:
            # Context-only turns may be discarded. Enforce the limit on emitted IDs.
            for i, key in enumerate(missing):
                labels[key] = next_id + i
        message += f" Insufficient solo speech for {len(missing)} local speaker ID(s)."
        if limit != 1:
            message += " Unmatched IDs were kept separate and may inflate the count."

    if any(
        labels[key] == labels[other]
        for key, others in conflicts.items()
        for other in others
    ):
        message += (
            " Overlapping local speakers share a global ID. Review their attribution."
        )
    warnings.warn(message, UserWarning, stacklevel=3)
    return {key: f"global_{label}" for key, label in labels.items()}


def _match_boundary(
    left: list[Segment],
    right: list[Segment],
    split: float,
    keep_left: list[bool],
    keep_right: list[bool],
    unmatched: set[str],
) -> None:
    # Pair observations, never identities. Prefer confirmed speaker matches and
    # only use timing for unresolved IDs. Each observation may be used once.
    candidates = []
    for i, a in enumerate(left):
        if not a.start_s <= split <= a.end_s:
            continue
        for j, b in enumerate(right):
            if not b.start_s <= split <= b.end_s or a.text.strip() != b.text.strip():
                continue
            same_id = a.speaker == b.speaker
            if (
                not same_id
                and a.speaker not in unmatched
                and b.speaker not in unmatched
            ):
                continue
            intersection = min(a.end_s, b.end_s) - max(a.start_s, b.start_s)
            union = max(a.end_s, b.end_s) - min(a.start_s, b.start_s)
            if intersection >= 0.8 * union:
                candidates.append((not same_id, -intersection / union, i, j))

    used_left: set[int] = set()
    used_right: set[int] = set()
    for _, _, i, j in sorted(candidates):
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        a, b = left[i], right[j]
        if (a.speaker in unmatched) != (b.speaker in unmatched):
            keep_left[i] = a.speaker not in unmatched
        else:
            center = (a.start_s + a.end_s + b.start_s + b.end_s) / 4
            keep_left[i] = center < split
        keep_right[j] = not keep_left[i]


def owned_turns(
    chunks: Sequence[AudioChunkWindow],
    results: Sequence[TranscriptionResult],
    mapping: dict[Speaker, str],
    duration: float,
    unmatched: set[str],
) -> list[Segment]:
    """Clip to actual chunk bounds and resolve shared boundary turns."""
    turns: list[list[Segment]] = []
    keep: list[list[bool]] = []
    for index, (chunk, result) in enumerate(zip(chunks, results)):
        turns.append([])
        keep.append([])
        for seg in result.segments:
            start = max(chunk.start_s, chunk.start_s + seg.start_s)
            end = min(duration, chunk.end_s, chunk.start_s + seg.end_s)
            if end <= start or round(end, 2) <= round(start, 2):
                continue
            mid = (start + end) / 2
            keep[-1].append(chunk.keep_start_s <= mid < chunk.keep_end_s)
            turns[-1].append(
                Segment(
                    speaker=mapping[chunk.index, seg.speaker],
                    start_s=start,
                    end_s=end,
                    text=seg.text,
                )
            )
        if index and chunks[index - 1].end_s > chunk.start_s:
            _match_boundary(
                turns[-2], turns[-1], chunk.keep_start_s, keep[-2], keep[-1], unmatched
            )
    return [
        seg
        for group, flags in zip(turns, keep)
        for seg, owned in zip(group, flags)
        if owned
    ]
