# Model Card — TinyGPT (Persian char-level transformer, NumPy from scratch)

Structured after the model-card convention: what it is, what it was measured
on, and what it is decidedly *not*. All numbers come from the repo's own
training/verification runs and are reproduced by its test suite.

| Field | Value |
|---|---|
| Architecture | Decoder-only transformer on a **reverse-mode autograd engine** — every primitive (matmul backward, softmax, layer-norm, Adam…) written in **raw NumPy** and verified against numerical gradients |
| Scale | **249k parameters**, character-level tokenization |
| Corpus | The same **six Persian documents** as the RAG assistant (`corpus/`, **9,665 chars**) — one dataset, two projects |
| Training | **65 s on CPU**, loss **4.89 → 1.22** |
| Correctness | grad-check errors **~1e-10** across primitives; **32 tests** green |
| Deployment | Runs **in the browser** via Pyodide/WASM — the unchanged repo code, no server; seed / temperature / top-k controls |
| License | MIT |
| Status | Educational demonstration |

## Intended use

- Learning how a transformer actually works end-to-end — forward, backward,
  optimizer — without a framework hiding the details.
- The in-browser playground: train/generate live, tweak seed, temperature and
  top-k, and watch Persian text emerge from raw matrix multiplications.

## Out-of-scope

- Any production text generation — the model is a 249k-parameter demo.
- Factual question answering (that is what the RAG assistant is for).
- Benchmarking against framework-trained models: different purpose, different scale.

## Known limitations (documented, not hidden)

- **Memorisation is real**: the train/val gap opens after ~step 300 — the model
  is memorising a 9.7k-char corpus, and this is stated openly in the docs.
- **Character-level output is often semi-coherent**: Persian-looking text with
  local structure, not long-range coherence.
- No content filtering on generated text — it can only echo the style of the
  corpus it was trained on.

## Reproduce

```bash
cd tiny-gpt-from-scratch
python -m pytest tests/ -q          # 32 passed
# training + grad-check entry points: README, src/data.py, src/engine
```

## Contact

Vulnerabilities: [private security advisories](https://github.com/Abolfazlrwm/Machine-Learning/security/advisories/new)
(see [SECURITY.md](../SECURITY.md)). Everything else: GitHub issues.
