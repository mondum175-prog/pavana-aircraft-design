from contextlib import nullcontext
import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from trl.trainer.utils import add_fused_lm_head
except ImportError:
    torch = None
else:
    from qwen_rl.packing import pack_policy_rows, score_packed_policy


@unittest.skipIf(torch is None, "Qwen training runtime required")
class PackingTests(unittest.TestCase):
    def setUp(self):
        self.tokens = torch.tensor([
            [0, 0, 0, 8, 4, 5, 7, 0],
            [4, 1, 3, 6, 5, 9, 8, 3],
            [0, 9, 8, 6, 5, 0, 0, 0],
        ])
        self.mask = (self.tokens > 0).long()
        self.completion_width = 3
        self.attention_calls = 0

    def reference_varlen_attention(self, module, query, key, value, attention_mask,
                                    *, cu_seq_lens_q, cu_seq_lens_k, max_length_q,
                                    max_length_k, position_ids, scaling, **kwargs):
        self.attention_calls += 1
        self.assertIsNone(attention_mask)
        self.assertEqual(cu_seq_lens_q.dtype, torch.int32)
        torch.testing.assert_close(cu_seq_lens_q, cu_seq_lens_k)
        boundaries = cu_seq_lens_q.tolist()
        lengths = [right - left for left, right in zip(boundaries, boundaries[1:])]
        self.assertEqual(max_length_q, max(lengths))
        self.assertEqual(max_length_k, max(lengths))
        self.assertEqual(position_ids.flatten().tolist(), [p for n in lengths for p in range(n)])
        chunks = []
        for left, right in zip(boundaries, boundaries[1:]):
            tile = slice(left, right)
            head_count = module.num_key_value_groups
            chunks.append(torch.nn.functional.scaled_dot_product_attention(
                query[..., tile, :], key[..., tile, :].repeat_interleave(head_count, dim=1),
                value[..., tile, :].repeat_interleave(head_count, dim=1), is_causal=True, scale=scaling,
            ))
        return torch.cat(chunks, dim=-2).transpose(1, 2).contiguous(), None

    def test_qwen_scores_vllm_support_and_gradients_match_padded_scoring(self):
        torch.manual_seed(71)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            head_dim=8, num_attention_heads=4, num_key_value_heads=2,
        ))
        model.config._attn_implementation = "sdpa"
        add_fused_lm_head(model, temperature=.8, outputs=("log_probs", "entropy"))

        labels = self.tokens.masked_fill(self.mask == 0, -100)
        labels[:, :-self.completion_width] = -100
        chosen = self.tokens[:, -self.completion_width:]
        support = torch.stack((chosen, (chosen + 3) % 32, (chosen + 5) % 32), dim=-1)
        dense_support = support.new_full((*self.tokens.shape, support.size(-1)), -1)
        dense_support[:, -self.completion_width:] = support
        padded = model(input_ids=self.tokens, attention_mask=self.mask, labels=labels,
                       support_ids=dense_support, fused_lm_head=True, use_cache=False)
        ref_logps = padded.log_probs[:, -self.completion_width:]
        weights = torch.arange(1, ref_logps.numel() + 1).reshape_as(ref_logps)
        (ref_logps * weights).sum().backward()
        expected_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        self.assertGreater(model.model.layers[0].self_attn.q_proj.weight.grad.abs().max().item(), 0.)
        model.zero_grad(set_to_none=True)

        model.config._attn_implementation = "flash_attention_2"
        with patch.dict(ALL_ATTENTION_FUNCTIONS, {"flash_attention_2": self.reference_varlen_attention}):
            scores, removed = score_packed_policy(
                model, self.tokens, self.mask, self.completion_width, autocast=nullcontext,
                compute_entropy=True, sampling_mask=support,
            )
            unrelated_tokens = self.tokens.clone()
            unrelated_tokens[0, 3:7] = torch.tensor([20, 21, 22, 23])
            # Test the second row without associated sampling supports, which
            # would otherwise no longer refer to the first row's changed targets.
            unchanged, _ = score_packed_policy(
                model, self.tokens, self.mask, self.completion_width, autocast=nullcontext,
            )
            perturbed, _ = score_packed_policy(
                model, unrelated_tokens, self.mask, self.completion_width, autocast=nullcontext,
            )
        logps, entropy, aux_loss = scores
        self.assertEqual(self.attention_calls, 6)
        self.assertEqual(removed, 8)
        self.assertIsNone(aux_loss)
        torch.testing.assert_close(logps, ref_logps, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(entropy, padded.entropy[:, -self.completion_width:], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(unchanged[0][1], perturbed[0][1], atol=0., rtol=0.)
        (logps * weights).sum().backward()
        for name, param in model.named_parameters():
            if name in expected_grads:
                torch.testing.assert_close(param.grad, expected_grads[name], atol=2e-5, rtol=1e-4, msg=name)

    def test_unsupported_masks_choose_padded_scoring(self):
        self.assertIsNone(pack_policy_rows(self.tokens[2:], self.mask[2:], self.completion_width))
        for column in (3, 4):
            hole = self.mask.clone()
            hole[1, column] = 0
            self.assertIsNone(pack_policy_rows(self.tokens, hole, self.completion_width))
        no_prompt = self.mask.clone()
        no_prompt[1, :5] = 0
        self.assertIsNone(pack_policy_rows(self.tokens, no_prompt, self.completion_width))
        self.assertIsNone(pack_policy_rows(self.tokens, self.mask, self.completion_width, self.tokens))


if __name__ == "__main__":
    unittest.main()
