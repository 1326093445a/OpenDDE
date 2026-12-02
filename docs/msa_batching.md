# Protein-MSA batching

OpenDDE supports multiple complexes per GPU forward with protein MSAs enabled.
Each complex can have a different sequence length, atom count and MSA depth.
The default batch size remains one; enable batching explicitly.

## Bundled example

Run from the repository root with the checkpoint and inference assets installed:

```bash
opendde pred -i examples/cofold/msa_batch.json -o output/msa_batch \
  --batch_size 2 --batch_max_padding_ratio 0.0 \
  --use_msa true --use_template false --use_rna_msa false \
  --sample 5 --cycle 10 --step 200
```

This job list selects 7r6r and 7pzb from `examples/cofold/example.json`, using
their bundled protein alignments and seed 101. No MSA search is needed. Each
design receives five structures and its own confidence files. The checkpoint,
BF16 mixed precision, Torch LayerNorm, TMK3 multiplication, cuEquivariance
attention and sample chunks retain their existing defaults. Install the optional
GPU dependencies described in [the kernel guide](kernels.md).

The example explicitly disables the padding cap so its unequal-length inputs
can share a forward. For production queues, prefer
`--batch_max_padding_ratio 1.0` to group only inputs with matching residue **and**
structural-token counts. These two example inputs then run as native singletons.
Changing grouping or padding can change BF16 predictions; see
[batching and padding](batching_and_padding.md).

## What is batched

The MSA module runs separately for each job at each recycle. Alignments are not
concatenated or padded together, and their depths need not match. The updated
token/pair representations are padded and passed together through Pairformer,
the structural refiner and the diffusion token transformer. Atom processing and
confidence calculations retain each job's original dimensions.

Each job has a separate MSA row-sampling generator on its tensor's device.
It starts from the inference seed, advances across recycles and restarts on an
OOM retry. Changing a batch partner does not change the selected MSA rows.
Diffusion retains its separate per-job random stream. The legacy serial path
uses its historical global MSA RNG, so matching seeds alone do not make serial
and native-batched predictions numerically identical.

Templates, RNA MSAs, TFG guidance and Fold-CP context parallelism remain
unsupported in native batching. Keep `num_workers=0` and `model.N_model_seed=1`;
per-job `modelSeeds` are supported. Optional screening, refill and CUDA replay
retain their existing constraints and remain off by default. MSA processing
happens before denoiser capture.

MSA depth adds memory use that the token padding cap and pair-token budget do
not measure. Start with two jobs per GPU. GPU OOM splitting restarts each job's
MSA sampling stream, but a changed batch shape can still change its prediction.
This implementation does not promise faster inference for every MSA workload.

For multiple GPUs, use the existing per-GPU job sharding or independent workers
with disjoint input lists. Each worker batches locally; protein-MSA support does
not change distributed initialization or enable Fold-CP for native batches.

## Validation, 2026-11-25

On a shared H200 using the production Torch 2.7.1 environment, the bundled pair
completed as one `2/2` batch at BF16 with two recycles, four diffusion steps and
five samples per design. The CLI wrote ten CIFs, ten confidence summaries and
ten full-confidence files. PAE, PDE and contact maps had the correct 245/600
token axes; atom confidence and mappings matched the 2,529/5,222 CIF atoms.
All confidence values were finite. Peak allocated memory was 34.03 GiB.
The reduced schedule checks execution and output ownership, not structure
quality or production throughput.

The inputs contained 703/12,424 MSA rows and 475/1,122 expanded structural tokens.
Separate instrumented runs confirmed actual batched trunk calls. Repeating the
pair and reversing its order matched bitwise across every compared output,
including coordinates and confidence. Sampled-row hashes matched across repeats,
reordering and a native singleton run. The singleton's predictions differed from
the padded pair, as expected from the existing BF16 shape sensitivity.

Focused CPU checks covered valid-first row selection, independent streams across
recycles/reordering/retries, mixed lengths and alignment depths, confidence
axes, bitwise repeatability and a controlled screening/refill partial tail.
Changing one job's MSA changed that job's prediction without changing its partner.
Seventeen archived no-MSA regression checks also passed. These checks were run
outside the repository; the removed test suite has not been restored.

This change has not been benchmarked at ten recycles/200 steps, on eight-job
batches, or with multiple GPUs. Real MSA batches with optional CUDA replay or
screening/refill have not been GPU-validated here. No speedup claim is made.
