# Examples

## `run_synthetic.py`

An end-to-end demonstration of the CEF pipeline on **generated** data — no real
scans are needed. It is the quickest way to confirm your environment is set up
correctly.

```bash
python examples/run_synthetic.py
```

What it does:

1. Generates a cohort of five patients (a smooth ellipsoidal "head" whose tissue
   structure is shared between baseline and follow-up, plus an intensity offset
   and noise). Each tumour is already present (hyperintense) at baseline and
   **changes** at follow-up:
   - `prog01` — enhancement increases (progression)
   - `prog02` — lesion grows *and* brightens (progression)
   - `resp01` — enhancement fades (response)
   - `resp02` — lesion fades *and* shrinks (response)
   - `stable01` — persistent, unchanged lesion (stable)
2. Builds a reference ECDF from the **healthy tissue** of those same pairs with
   `cef.build_reference_distribution` — the tumour (label `2`) is excluded, so no
   separate stable cohort is needed (this mirrors how the ECDF was fit in the
   paper) — then runs the whole cohort through `cef.process_dataset`.
3. Prints a per-patient summary, showing which pairs yielded significant
   clusters (with size, TDP lower bound, and direction) and which did not, then
   the per-patient Contrast Enhancement Fractions (`cef_prog`, `cef_resp`)
   rolled up from those clusters.



By default everything is written to a temporary directory created in the
current working directory; the path is
printed at startup. Pass `--workdir /path/to/dir` to choose the location
yourself. Nothing is cleaned up automatically, so you can inspect the generated
NIfTIs and result CSVs afterwards.

> **Requires the full environment**, including R and the ARIbrain package (see
> the top-level [README](../README.md#installation)). 
