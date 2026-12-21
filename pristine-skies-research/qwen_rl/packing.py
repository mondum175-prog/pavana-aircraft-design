"""Padding-free token scoring for TRL's text-only GRPO batches."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PackedRows:
    model_inputs: dict
    completion_mask: torch.Tensor
    packed_completion_mask: torch.Tensor
    padding_tokens_removed: int

    def restore(self, scores):
        # TRL's fused LM head returns seq_len - 1 values when it shifts labels.
        selected = self.packed_completion_mask[:, 1:].to(scores.device)
        if scores.shape != selected.shape:
            raise RuntimeError("TRL returned unexpected fused LM head score dimensions")
        mask = self.completion_mask.to(scores.device)
        return scores.new_zeros(mask.shape).masked_scatter(mask, scores[selected])


def pack_policy_rows(input_ids, attention_mask, completion_width, sampling_mask=None):
    """Pack contiguous real tokens and keep their row and completion positions."""
    rows, width = input_ids.shape
    if not rows or not 0 < completion_width < width or attention_mask.shape != input_ids.shape:
        return None
    if sampling_mask is not None and (
        sampling_mask.ndim != 3 or sampling_mask.shape[:2] != (rows, completion_width)
    ):
        return None

    prompt_width = width - completion_width
    real = attention_mask == 1
    completion_mask = real[:, prompt_width:]
    integer_mask = real.to(torch.int32)
    lengths = integer_mask.sum(dim=1, dtype=torch.int32)
    starts = integer_mask.argmax(dim=1)
    ends = width - integer_mask.flip(dims=(1,)).argmax(dim=1)
    valid = (
        ((attention_mask == 0) | real).all()
        & (lengths > 0).all()
        & (ends - starts == lengths).all()
        & (starts < prompt_width).all()
        & completion_mask.any()
    )
    if not valid.item():
        return None

    columns = torch.arange(width, device=input_ids.device)
    positions = (columns - starts[:, None])[real][None, :]
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(dim=0, dtype=torch.int32)))
    max_length = int(lengths.max())
    packed_ids = input_ids[real][None, :]
    packed_completion = (columns.expand(rows, -1)[real] >= prompt_width)[None, :]
    # Every segment begins with at least one ignored prompt token, so the fused
    # head cannot score a segment's first token from the preceding segment.
    inputs = {
        "input_ids": packed_ids,
        "attention_mask": None,
        "position_ids": positions,
        "cu_seq_lens_q": offsets,
        "cu_seq_lens_k": offsets,
        "max_length_q": max_length,
        "max_length_k": max_length,
        "use_cache": False,
        "labels": packed_ids.masked_fill(~packed_completion, -100),
        "fused_lm_head": True,
    }
    if sampling_mask is not None:
        support_ids = sampling_mask.new_full((*packed_ids.shape, sampling_mask.shape[-1]), -1)
        support_ids[packed_completion] = sampling_mask[completion_mask]
        inputs["support_ids"] = support_ids
    return PackedRows(inputs, completion_mask, packed_completion, input_ids.numel() - packed_ids.numel())


def score_packed_policy(model, input_ids, attention_mask, completion_width, *, autocast,
                        batch_size=None, compute_entropy=False, sampling_mask=None):
    """Use the existing fused head and return the original TRL score layout."""
    batch_size = batch_size or input_ids.size(0)
    if not batch_size:
        return None
    packed_batches = []
    for start in range(0, input_ids.size(0), batch_size):
        sl = slice(start, start + batch_size)
        support = sampling_mask[sl] if sampling_mask is not None else None
        packed = pack_policy_rows(input_ids[sl], attention_mask[sl], completion_width, support)
        if packed is None:
            return None
        packed_batches.append(packed)
    if not packed_batches:
        return None

    logps = []
    entropies = []
    for packed in packed_batches:
        with autocast():
            outputs = model(**packed.model_inputs)
        logps.append(packed.restore(outputs.log_probs))
        if compute_entropy:
            entropies.append(packed.restore(outputs.entropy))
    scores = (torch.cat(logps), torch.cat(entropies) if compute_entropy else None, None)
    return scores, sum(packed.padding_tokens_removed for packed in packed_batches)
