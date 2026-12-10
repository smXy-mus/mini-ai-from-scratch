# Android and Windows shared-model plan

## Product requirements

The project must remain fully local and must not download pretrained model weights or call hosted language-model APIs. The same randomly initialized decoder-only Transformer must be trainable and usable for chat on both Windows and Android.

A model package must be movable in both directions:
- Windows -> Android: architecture config, tokenizer, model weights, optimizer state and training counters.
- Android -> Windows: the same data, with no machine-specific absolute paths.

## Candidate Android runtime: LiteRT

LiteRT exposes named model signatures that can be called from Android. The on-device training design uses four explicit entry points:

- `train(tokens, targets)`: one forward/backward/optimizer step and a loss value.
- `infer(tokens)`: next-token logits.
- `get_state()`: export all trainable tensors and optimizer state.
- `set_state(state)`: restore tensors and optimizer state.

The app owns tokenization, sequence batching, sampling, dataset import, progress display, cancellation and checkpoint files. It must not depend on a network connection after installation.

The exported model graph is fixed. Training updates tensor values, not the architecture. A model package therefore contains a versioned config and tokenizer alongside the LiteRT graph and portable tensor state.

## Important feasibility gate

Google documents on-device training through LiteRT signatures and a separate Android LLM pathway using Keras. However, the published LLM pathway fine-tunes a pretrained GPT-2 model; it does not prove that this repository's custom from-scratch GPT graph will convert with all required backward and optimizer operations.

Before implementing the full Android UI, a minimal custom decoder-only Transformer must pass all of these checks:

1. Convert a randomly initialized model to LiteRT without Select TF Ops if possible.
2. Invoke the training signature on Android CPU and verify that loss changes.
3. Invoke inference before and after a training step and verify that outputs change.
4. Save all model and optimizer tensors, recreate the interpreter, restore them, and verify identical logits.
5. Export the same tensors to Windows and verify matching logits within a documented tolerance.

If the converter cannot support a required operation, replace that operation with a supported equivalent or stop and document the limitation. Do not ship a UI that pretends training works.

## Resource-aware defaults

Mobile training must use a separate small preset, conservative batch size, short context, CPU thread limits and explicit pause/cancel controls. Training should run away from the UI thread, report loss and throughput, and warn about heat, battery and storage. The user must be able to choose a smaller configuration rather than having the app silently allocate all available memory.

The Windows preset may use larger context, batch sizes and hardware acceleration. Both platforms must still share the same architecture and tensor naming.

## Current implementation status

The current branch still contains the original PyTorch desktop engine. Checkpoint format v2 now embeds the complete BPE tokenizer and no longer requires its absolute file path. Resume uses the checkpoint tokenizer and rejects incompatible architecture settings.

The LiteRT/Keras model, converter validation, Android application and cross-platform tensor interchange are not implemented yet. They are separate milestones and must not be described as finished until the feasibility checks above pass.
