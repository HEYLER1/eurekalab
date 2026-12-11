# Spanish document examples

`acta.png` (1240 × 1706) and `oficio.png` (1074 × 1510) are local Spanish-language
RGBA documents used in the first MVP 0 smoke runs (`mvp0-first-attempt`,
`mvp0-local-two`, `mvp0-final-smoke`; see [docs/baseline.md](../../docs/baseline.md)).

They have no independent annotations and are **not** part of the evaluated
benchmark. They previously lived under `TEXTRON_datasets/.../PhDIndic11_Devanagari`,
which wrongly suggested they were Devanagari pages.

```bash
.venv/bin/python run_baseline.py \
  --input-dir examples/spanish/images \
  --params results/params/SAP_8LF_params.pkl \
  --model-cache .cache/doctr \
  --run-id spanish-smoke
```
