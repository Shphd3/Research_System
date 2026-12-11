"""Count K1 matrix multiply FLOPs at the registered sequence length."""
import json


def budget():
    width, length, heads = 512, 512, 8
    experts, active, hidden, vocabulary = 32, 4, 352, 16384
    per_update, updates = 32768, 3000
    context = 2 * 4 * width * experts

    def forward(read_passes, logit_passes):
        ffn_calls = 10 + read_passes
        linear_macs = (
            (5 + 9 * 4 + 6 * 2 + read_passes * 4) * width**2
            + (27 + 9 + 24 + read_passes) * width * heads
            + ffn_calls * width * experts
            + ffn_calls * 3 * active * width * hidden
            + logit_passes * width * vocabulary
        )
        # L0 softcap and the 24 late joint slot products use full squares.
        # Native SDPA has a causal ideal and a dense-square bound.
        native_sdpa_calls = 9 + 5 + 2 * read_passes
        return [
            2 * (linear_macs + 2 * width * (25 * length + native_sdpa_calls * visible))
            + context
            for visible in ((length + 1) / 2, length)
        ]

    train_forward = forward(4, 4 - (2 + 3 + 4) / length)
    train_forward_backward = [3 * flops - context for flops in train_forward]
    # Five Newton–Schulz iterations, each with three products on the short
    # axis. Fifteen square matrices and ninety-six expert matrices.
    muon = 5 * (15 * 6 * width**3 + 96 * 2 * (2 * hidden**2 * width + hidden**3))
    return {
        'unit': 'FLOP, two per multiply-accumulate',
        'bounds': ['ideal causal native SDPA', 'dense-square native SDPA'],
        'training_forward_per_input_token': train_forward,
        'training_forward_backward_per_input_token': train_forward_backward,
        'inference_forward_per_input_token': forward(1, 1),
        'muon_gemm_per_update': muon,
        'training_with_muon_over_3000_updates': [
            (flops * per_update + muon) * updates for flops in train_forward_backward
        ],
        'context_branch_forward_per_input_token': context,
        'context_branch_forward_backward_per_input_token': 2 * context,
        'scope': 'Mathematical GEMMs. Excludes hardware tile padding, '
                 'kernel elementwise operations, AdamW, and scalar reductions.',
    }


if __name__ == '__main__':
    print(json.dumps(budget(), indent=2))
