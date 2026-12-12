# Nemotron 3.5 Lightning full fine-tuning

The default trains nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 in BF16 with 16 of the 128 experts on each of eight GPUs. No eight-GPU measurement is available for this revision.

## Sequence mixing

Each Mamba layer projects the input once. A Triton kernel reads the packed projection directly and computes the four-tap causal convolution, SiLU activation and time steps. The convolution stops at document boundaries. Backward writes convolution gradients into the projection gradient buffer. Each group of 512 channels shares one root mean square for the gated normalization.

The state space scan divides the sequence into 128-token chunks. Each thread block computes a tile of local states and propagates its FP32 carry across chunks. Backward reverses the recurrence. Both directions write only the states that the row kernels read. The scan accumulates BF16 products in FP32 and keeps mixed products in FP32 by default. Backward reduces shared key and query gradients across heads.

The training callback profiles recomputation on step two when each sequence fills whole 128-token chunks and the estimated Mamba graph fits in 1.5 GiB. It charges every token in the local batch and uses the smallest memory allowance across the eight GPUs. Retained layers can replay the Mamba mixer, packed attention or shared expert with fresh inputs and weights. Routing and communication stay outside the graph. Set `HALO_NEMOTRON_PROJECT_CONV=1` to test a fused input projection and convolution within a Mamba graph.

## Expert communication

The router adds a balancing bias to select six experts per token and normalizes the original sigmoid scores. DeepEP sends BF16 activations by default. A second stream computes expert weight gradients while the first computes and returns input gradients. The down projection reconstructs squared ReLU values from the live rows of each expert. The separate `HALO_NEMOTRON_LOW_LATENCY=1` experiment requires a compatible DeepEP V1 node with IBGDA and a queue depth of at least 2,050. Each rank sends the same number of rounds based on the configured token budget. Each round uses at most 1 GiB per BF16 receive buffer.

Set both `HALO_NEMOTRON_FP8=1` and `HALO_NEMOTRON_FP8_DISPATCH=1` to request DeepGEMM expert projections and DeepEP FP8 communication. Each group of 128 values has one FP32 scale. The receive side pads each expert to a multiple of 128 assignments and zeros the extra gates. Backward reconstructs inputs from FP8, so gradients can differ from BF16. Every GPU must pass the shape and memory checks. The cache holds at most 2,048 MiB of packed weights and scales per process by default. This mode excludes low-latency dispatch.

## Loss and tokenization

The trainer shifts labels within each sequence and selects supervised positions before the vocabulary projection. Quack computes the summed loss and the trainer supplies the denominator. A separate bounded projection preserves token accuracy. The optional strict comparison checks the loss, predictions and gradients against Liger. Set HALO_NEMOTRON_QUACK_CHECK to 1 for this diagnostic. Set `HALO_NEMOTRON_FUSED_ROUTER=0` to use the standard router.

For packed raw text, a single native gigatoken encoder can process Arrow batches on the available CPU cores. Halo checks the tokenizer and library versions and compares token IDs on a probe batch before the bulk encoding step. The fallback uses Hugging Face tokenizers. The bake preserves document order and appends the configured end token.
