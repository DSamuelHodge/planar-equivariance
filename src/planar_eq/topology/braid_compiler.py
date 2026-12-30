"""Braid-word simplification and BFS prefix-trie batch compilation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from planar_eq.topology.projection import ProjectedBraid


@dataclass(frozen=True)
class CompiledBraidBatch:
    """Precompiled braid-word multiplicity table + prefix trie for fast repeated evaluation.

    Eliminates per-epoch word simplification, dictionary hashing, and redundant prefix
    matrix multiplications during trainable-`q` optimization across 2-, 3-, and 4-strand braids.
    """

    num_strands: int
    batch_size: int
    unique_words: Tuple[Tuple[Tuple[int, int], ...], ...]
    multiplicity: torch.Tensor        # (B, U) float64 on CPU
    w_means: torch.Tensor             # (B,) float64 on CPU
    c_means: torch.Tensor             # (B,) float64 on CPU
    word_writhes: Tuple[int, ...]     # (U,)
    max_abs_power: int
    used_slots: Tuple[int, ...]
    # BFS prefix trie: edges is list of (parent_node_idx, slot, power, child_node_idx)
    trie_num_nodes: int
    trie_levels: Tuple[Tuple[Tuple[int, int, int, int], ...], ...]
    word_node_idx: Tuple[int, ...]    # (U,) maps unique word index -> trie node index


def _simplify_braid_word(word: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """Cancel adjacent inverse generators and merge identical adjacent slots."""
    stack: List[Tuple[int, int]] = []
    for slot, pwr in word:
        p = int(pwr)
        if p == 0:
            continue
        if stack and stack[-1][0] == slot:
            np_pwr = stack[-1][1] + p
            if np_pwr == 0:
                stack.pop()
            else:
                stack[-1] = (slot, np_pwr)
        else:
            stack.append((slot, p))
    return tuple(stack)


def compile_braid_batch(
    projected_batch: Sequence[Sequence[ProjectedBraid]],
    num_strands: int,
) -> CompiledBraidBatch:
    """Compile a batch of multi-view `ProjectedBraid` objects into a reusable `CompiledBraidBatch`."""
    word_to_idx: dict[Tuple[Tuple[int, int], ...], int] = {}
    unique_words: List[Tuple[Tuple[int, int], ...]] = []
    B = len(projected_batch)
    row_counts: List[dict[int, float]] = []
    w_means = torch.zeros(B, dtype=torch.float64)
    c_means = torch.zeros(B, dtype=torch.float64)

    for b_idx, views in enumerate(projected_batch):
        n_v = float(max(1, len(views)))
        counts: dict[int, float] = {}
        w_acc = 0.0
        c_acc = 0.0
        for pb in views:
            simp = _simplify_braid_word(pb.crossings)
            u_idx = word_to_idx.get(simp)
            if u_idx is None:
                u_idx = len(unique_words)
                word_to_idx[simp] = u_idx
                unique_words.append(simp)
            counts[u_idx] = counts.get(u_idx, 0.0) + (1.0 / n_v)
            w_acc += float(pb.writhe)
            c_acc += float(pb.num_crossings)
        row_counts.append(counts)
        w_means[b_idx] = w_acc / n_v
        c_means[b_idx] = c_acc / n_v

    U = len(unique_words)
    M = torch.zeros((B, U), dtype=torch.float64)
    for b_idx, counts in enumerate(row_counts):
        for u_idx, val in counts.items():
            M[b_idx, u_idx] = val

    children: List[dict[Tuple[int, int], int]] = [{}]
    levels: List[List[Tuple[int, int, int, int]]] = []
    word_node_idx: List[int] = []
    max_abs = 0
    used_slots_set: set[int] = set()
    word_writhes: List[int] = []

    for simp in unique_words:
        cur = 0
        w_sum = 0
        for depth, (slot, pwr) in enumerate(simp):
            w_sum += pwr
            if abs(pwr) > max_abs:
                max_abs = abs(pwr)
            used_slots_set.add(slot)
            key = (slot, pwr)
            nxt = children[cur].get(key)
            if nxt is None:
                nxt = len(children)
                children[cur][key] = nxt
                children.append({})
                while len(levels) <= depth:
                    levels.append([])
                levels[depth].append((cur, slot, pwr, nxt))
            cur = nxt
        word_node_idx.append(cur)
        word_writhes.append(w_sum)

    return CompiledBraidBatch(
        num_strands=num_strands,
        batch_size=B,
        unique_words=tuple(unique_words),
        multiplicity=M,
        w_means=w_means,
        c_means=c_means,
        word_writhes=tuple(word_writhes),
        max_abs_power=max_abs,
        used_slots=tuple(sorted(used_slots_set)),
        trie_num_nodes=len(children),
        trie_levels=tuple(tuple(lv) for lv in levels),
        word_node_idx=tuple(word_node_idx),
    )


def _embed_slot_op(op_4x4: torch.Tensor, slot: int, num_strands: int) -> torch.Tensor:
    """Embed a 2-strand `4x4` operator at adjacent strand slot `(slot, slot + 1)`."""
    dim = 1 << num_strands
    left = 1 << slot
    right = 1 << (num_strands - 2 - slot)
    res = op_4x4
    if left > 1:
        res = torch.kron(torch.eye(left, device=op_4x4.device, dtype=op_4x4.dtype), res)
    if right > 1:
        res = torch.kron(res, torch.eye(right, device=op_4x4.device, dtype=op_4x4.dtype))
    return res.reshape(dim, dim)
