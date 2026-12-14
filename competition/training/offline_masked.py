"""Halo 1.3.0 offline GRPO entry: Arrow fix 0002 plus assistant masking 0004.

Importing this module needs only stdlib. Runtime collation needs PyTorch and Halo.
The entry enables both fixes for the ordinary padded collator; CP/PP are refused.
Statistics are per collator instance (and thus per data-loader worker), not global.
"""
from __future__ import annotations

import inspect
import logging
import operator
import sys


def _ids(values, name):
    result = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{name} must contain integer token IDs, not bool")
        try:
            number = operator.index(value)
        except TypeError as exc:
            raise ValueError(f"{name} must contain integer token IDs") from exc
        if number < 0:
            raise ValueError(f"{name} must contain nonnegative token IDs")
        result.append(number)
    return result


def compute_harmony_assistant_mask(token_ids, start_asst_ids, end_token_ids, return_token_ids):
    """Return a list[int] mask including assistant headers AND their terminators.

    start_asst_ids is the encoded '<|start|>assistant' prefix; its first ID
    must be the single structural '<|start|>' token. end_token_ids is a set/list
    of individual terminators (include '<|end|>' AND '<|call|>'); return_token_ids
    contains individual '<|return|>' IDs. No header means no inferred assistant.
    To handle an open generation header, scan prompt+completion then slice.
    Assumes well-formed Harmony with reserved structural IDs, not escaped text.
    """
    tokens = _ids(token_ids, "token_ids")
    prefix = _ids(start_asst_ids, "start_asst_ids")
    ends = set(_ids(end_token_ids, "end_token_ids")) | set(_ids(return_token_ids, "return_token_ids"))
    if len(prefix) < 2 or not ends or prefix[0] in ends:
        raise ValueError("Need a structural start + role prefix and distinct terminators")
    active = False
    mask = []
    for i, token in enumerate(tokens):
        if token == prefix[0]:
            active = tokens[i:i + len(prefix)] == prefix
        mask.append(int(active))
        if token in ends:
            active = False
    return mask


def apply_dapo_overlong_filter(completion_ids, mask, max_completion_length,
                               return_token_id, call_token_id):
    """Copy mask, zeroing cap-reaching rows without a final return/call.

    No slicing: completion and reference alignment must already be established.
    Exact-cap unfinished rows are conservatively treated as truncated; a short
    unfinished row is not detectable by this rule. None disables the cap check.
    """
    ids = _ids(completion_ids, "completion_ids")
    result = _ids(mask, "mask")
    terminals = _ids([return_token_id, call_token_id], "terminal IDs")
    if len(result) != len(ids) or any(x not in (0, 1) for x in result):
        raise ValueError("Mask must be binary and have one value per completion token")
    if max_completion_length is None:
        return result
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length must be positive or None")
    if len(ids) > max_completion_length:
        raise ValueError("Completion exceeds cap: tokenize/truncate before computing reference scores")
    if len(ids) == max_completion_length and ids[-1] not in terminals:
        return [0] * len(ids)
    return result


def harmony_token_spec(tokenizer):
    """Resolve IDs from the actual training tokenizer; never hard-code GPT IDs."""
    specials = {}
    for text in ("<|start|>", "<|end|>", "<|call|>", "<|return|>"):
        ids = _ids(tokenizer.encode(text, add_special_tokens=False), text)
        if len(ids) != 1 or ids[0] == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"Harmony structural marker must be one known token: {text}")
        specials[text] = ids[0]
    if len(set(specials.values())) != 4:
        raise ValueError("Harmony structural IDs must be distinct")
    prefix = _ids(tokenizer.encode("<|start|>assistant", add_special_tokens=False), "assistant prefix")
    # Stop before the dot: byte-BPE may merge '.read' rather than encode '.' alone.
    tool_prefixes = [
        _ids(tokenizer.encode(text, add_special_tokens=False), "tool prefix")
        for text in ("<|start|>functions", "<|start|>tool")
    ]
    for p in [prefix, *tool_prefixes]:
        if len(p) < 2 or p[0] != specials["<|start|>"]:
            raise ValueError("Tokenizer does not preserve Harmony start/role prefix")
    return dict(start_asst_ids=prefix,
                end_token_ids=[specials["<|end|>"], specials["<|call|>"]],
                return_token_ids=[specials["<|return|>"]], tool_prefixes=tool_prefixes)


class AssistantMaskedOfflineGRPOCollator:
    """Wrap the original collator; replace only completion_attention_mask.

    All original fields, padding and reference log probabilities pass through.
    Reserved role markers must be present in the completion or in its prompt.
    The mask is intended for the standard Halo trainer's policy AND KL losses;
    the trainer implementation is not bundled here and needs integration review.
    assistant_token_frac counts assistant tokens before overlong filtering.
    tool_tokens_masked_out counts recognized tool prefixes; manual ID callers
    must supply tool_prefixes for that diagnostic. No telemetry enters model kwargs.
    """
    def __init__(self, pad_token_id=0, *, tokenizer=None, max_completion_length=None,
                 base_collator=None, start_asst_ids=None, end_token_ids=None,
                 return_token_ids=None, tool_prefixes=(),
                 mask_tool_outputs_in_completion=True, dapo_overlong_filter=True,
                 separate_loss_mask=False):
        self.separate_loss_mask = bool(separate_loss_mask)
        if base_collator is None:
            from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
            base_collator = OfflineGRPODataCollatorWithPadding(pad_token_id=pad_token_id)
        self.base_collator = base_collator
        self.pad_token_id = pad_token_id
        if tokenizer is not None:
            spec = harmony_token_spec(tokenizer)
            start_asst_ids, end_token_ids = spec['start_asst_ids'], spec['end_token_ids']
            return_token_ids, tool_prefixes = spec['return_token_ids'], spec['tool_prefixes']
        self.start_asst_ids = _ids(start_asst_ids or [], 'start_asst_ids')
        self.end_token_ids = _ids(end_token_ids or [], 'end_token_ids')
        self.return_token_ids = _ids(return_token_ids or [], 'return_token_ids')
        if len(self.end_token_ids) != 2 or len(self.return_token_ids) != 1:
            raise ValueError('Provide end/call IDs in that order and one return ID')
        compute_harmony_assistant_mask([], self.start_asst_ids, self.end_token_ids, self.return_token_ids)
        apply_dapo_overlong_filter([], [], max_completion_length,
                                  self.return_token_ids[0], self.end_token_ids[1])
        self.tool_prefixes = list(tool_prefixes)
        self.max_completion_length = max_completion_length
        self.mask_tool_outputs_in_completion = mask_tool_outputs_in_completion
        self.dapo_overlong_filter = dapo_overlong_filter
        self.mask_stats = dict(rows=0, completion_tokens=0, assistant_tokens=0,
                               trained_tokens=0, assistant_token_frac=0.0,
                               tool_tokens_masked_out=0, overlong_truncated_rows_zeroed=0)

    def __call__(self, features):
        import torch
        # Delegate validation, padding, empty-row substitution, and reference handling.
        output = self.base_collator(features)
        masks = torch.zeros_like(output['completion_attention_mask'])
        totals = dict(rows=0, completion_tokens=0, assistant_tokens=0,
                      trained_tokens=0, tool_tokens_masked_out=0,
                      overlong_truncated_rows_zeroed=0)
        for i, row in enumerate(features):
            ids = list(row['completion_input_ids'])
            prompt = list(row['prompt_input_ids'])
            combined = prompt + ids
            assistant = compute_harmony_assistant_mask(
                combined, self.start_asst_ids, self.end_token_ids, self.return_token_ids)[len(prompt):]
            selected = assistant if self.mask_tool_outputs_in_completion else [1] * len(ids)
            if self.dapo_overlong_filter:
                selected = apply_dapo_overlong_filter(
                    ids, selected, self.max_completion_length,
                    self.return_token_ids[0], self.end_token_ids[1])
            zeroed = bool(self.dapo_overlong_filter and self.max_completion_length is not None
                          and len(ids) == self.max_completion_length
                          and ids[-1] not in (self.return_token_ids[0], self.end_token_ids[1]))
            if ids:
                masks[i, :len(ids)] = torch.tensor(selected, dtype=masks.dtype, device=masks.device)
            tool_mask = [0] * len(ids)
            for prefix in self.tool_prefixes:
                candidate = compute_harmony_assistant_mask(
                    combined, prefix, self.end_token_ids, self.return_token_ids)[len(prompt):]
                tool_mask = [max(a, b) for a, b in zip(tool_mask, candidate)]
            totals['rows'] += 1
            totals['completion_tokens'] += len(ids)
            totals['assistant_tokens'] += sum(assistant)
            totals['trained_tokens'] += sum(selected)
            totals['tool_tokens_masked_out'] += sum(t and not m for t, m in zip(tool_mask, selected))
            totals['overlong_truncated_rows_zeroed'] += int(zeroed)
        # Keep completion_attention_mask contiguous when separate_loss_mask=True so
        # FlashAttention-4 and Halo dense_row_spans attend across tool outputs while
        # offline_loss supervises only assistant turns (Bug #0004B).
        if self.separate_loss_mask:
            output['completion_loss_mask'] = masks
        else:
            output['completion_attention_mask'] = masks
        for key, value in totals.items():
            self.mask_stats[key] += value
        self.mask_stats['assistant_token_frac'] = (
            self.mask_stats['assistant_tokens'] / self.mask_stats['completion_tokens']
            if self.mask_stats['completion_tokens'] else 0.0)
        logging.getLogger(__name__).info('mask_stats=%s', self.mask_stats)
        return output


def install_arrow_schema_fix(offline_mod, Dataset, DatasetDict):
    """Preserve 0002's rebuilding behavior and pass through unrelated maps."""
    original = offline_mod.coordinated_map

    def safe_map(dataset, map_fn, desc=None, **kwargs):
        if desc != 'Applying chat templates':
            return original(dataset, map_fn, desc=desc, **kwargs)

        def render_split(split):
            rows = []
            for row in split:
                rendered = map_fn(dict(row))
                if not isinstance(rendered['prompt'], str):
                    raise TypeError('rendered prompt must be str')
                comps = rendered['completions']
                if not isinstance(comps, list) or not all(isinstance(c, str) for c in comps):
                    raise TypeError('rendered completions must be list[str]')
                rows.append(dict(prompt=rendered['prompt'], completions=comps,
                                 rewards=[float(r) for r in rendered['rewards']]))
            return Dataset.from_list(rows)
        if isinstance(dataset, DatasetDict):
            return DatasetDict({k: render_split(v) for k, v in dataset.items()})
        return render_split(dataset)
    offline_mod.coordinated_map = safe_map


def install_masked_trainer(offline_mod):
    """Use the trainer's actual tokenizer/config; fail closed on unknown wiring.

    Replacement happens before Trainer initialization so any eager data-loader
    construction also sees the corrected collator. No changes to CP/PP classes.
    """
    from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
    original = offline_mod.OfflineGRPOTrainer
    signature = inspect.signature(original.__init__)

    class MaskedTrainer(original):
        def __init__(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            values = dict(bound.arguments)
            # Some trainers accept all ordinary HF arguments through **kwargs.
            for name, param in signature.parameters.items():
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    values.update(values.get(name, {}))
            config = values.get('args')
            tokenizer = values.get('processing_class') or values.get('tokenizer')
            collator = values.get('data_collator')
            if config is None or tokenizer is None:
                raise RuntimeError('0004 requires args and processing_class/tokenizer')
            if not hasattr(config, 'max_completion_length'):
                raise RuntimeError('0004 could not find max_completion_length')
            pconf = values.get('parallelism_config')
            if pconf is not None and (getattr(pconf, 'is_cp_mode', False) or getattr(pconf, 'pp_size', 1) > 1):
                raise RuntimeError('0004 masked entry does not support context or pipeline parallelism')
            if collator is not None:
                if type(collator) is not OfflineGRPODataCollatorWithPadding:
                    raise RuntimeError('0004 requires args, processing_class/tokenizer, and the standard padded collator')
                if getattr(config, 'max_length', None) is not None and pconf is None:
                    raise RuntimeError('0004 masked entry does not support pipeline parallelism')
                replacement = AssistantMaskedOfflineGRPOCollator(
                    pad_token_id=collator.pad_token_id, tokenizer=tokenizer,
                    max_completion_length=config.max_completion_length, base_collator=collator)
                if 'data_collator' in bound.arguments:
                    bound.arguments['data_collator'] = replacement
                else:
                    var_kw = next((n for n, p in signature.parameters.items()
                                   if p.kind == inspect.Parameter.VAR_KEYWORD), None)
                    if var_kw is None:
                        raise RuntimeError('0004 cannot replace trainer data_collator')
                    bound.arguments[var_kw]['data_collator'] = replacement
                original.__init__(*bound.args, **bound.kwargs)
            else:
                # Real Halo 1.3.0 OfflineGRPOTrainer constructs OfflineGRPODataCollatorWithPadding internally.
                original.__init__(*bound.args, **bound.kwargs)
                built = getattr(self, 'data_collator', None)
                if type(built) is not OfflineGRPODataCollatorWithPadding:
                    raise RuntimeError(f'0004 requires OfflineGRPODataCollatorWithPadding, got {type(built).__name__}')
                self.data_collator = AssistantMaskedOfflineGRPOCollator(
                    pad_token_id=built.pad_token_id, tokenizer=tokenizer,
                    max_completion_length=config.max_completion_length, base_collator=built,
                    separate_loss_mask=True)
                logging.getLogger(__name__).info(
                    'Halo 0004 active: installed AssistantMaskedOfflineGRPOCollator with separate completion_loss_mask (max_completion_length=%s)',
                    config.max_completion_length,
                )

        def _row_loss_token_counts(self, batch):
            if getattr(self, 'parallelism_config', None) is not None and self.parallelism_config.is_cp_mode:
                return super()._row_loss_token_counts(batch)
            if 'completion_loss_mask' in batch:
                import torch
                return batch['completion_loss_mask'].sum(dim=1, dtype=torch.float32)
            return super()._row_loss_token_counts(batch)

        def _compute_loss_inner(self, model, inputs, normalizer=None):
            if self.parallelism_config.is_cp_mode:
                return self._compute_cp_loss_inner(model, inputs, normalizer)
            import torch
            from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
            from halo.trainers.grpo.objective.offline_loss import offline_loss
            input_ids, attention_mask, logits_to_keep = self._joined_rows(inputs)
            loss_mask = inputs.get('completion_loss_mask', inputs['completion_attention_mask'])
            advantages = inputs['advantage']
            logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)
            ref_logps = None
            if self.beta != 0.0:
                if self._precompute_reference:
                    ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                    if ref_logps is None:
                        raise RuntimeError('Offline GRPO needs the checkpointed run-start reference on every row')
                else:
                    with torch.no_grad(), self._reference_policy() as reference:
                        ref_logps = self._get_per_token_logps(reference, input_ids, attention_mask, logits_to_keep)
            per_token_loss, sample_values = self._token_objective(
                logps, advantages, ref_logps, self._live_min_log_prob
            )
            loss = offline_loss(
                per_token_loss,
                loss_mask,
                inputs['group_size'],
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
                normalizer=normalizer,
            )
            self._record_sign_metrics(sample_values, advantages, loss_mask)
            return loss
    offline_mod.OfflineGRPOTrainer = MaskedTrainer


def main():
    from datasets import Dataset, DatasetDict
    import scripts.training.grpo.offline as offline_mod
    from halo.entrypoints.script import with_distributed_teardown
    install_arrow_schema_fix(offline_mod, Dataset, DatasetDict)
    install_masked_trainer(offline_mod)
    with_distributed_teardown(offline_mod.main)()


if __name__ == '__main__':
    sys.exit(main())
