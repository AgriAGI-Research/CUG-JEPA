# CUG-JEPA manuscript

**CUG-JEPA: Continual Test-Time Adaptation of Latent World Models under Visual Condition Shifts** is a preprint by Siyu He, Zonghui Wang, Jinming Pan & Yefeng Yang (Zhejiang University). The 32-page IR-v2 PDF includes the references and appendices. The manuscript may change before publication.

## Task batches

Section 4.1 defines a task by its shape and physical start and goal states. The primary evaluation covered 423 distinct tasks in 450 episodes per method. The additional batch excluded the tasks sampled with seeds 100 and 200. Six of its 90 tasks also occur in the five-seed primary batch (two per shape), leaving 84 new tasks. The additional evaluation reused seed 100.

Figure 3(c) shows the reversal in success rates. Section 5 counts every run once, including all 540 episodes per core method over 507 distinct tasks. Table B2 accounts for 135 primary runs plus 12 additional runs, giving 4,410 episodes in 147 runs. The matched reruns in Table 1 are reported separately.

## IR-v2 files

[PDF](CUG-JEPA.pdf) · [LaTeX source](source/main.tex) · [Overleaf ZIP](CUG-JEPA_IR-v2_Overleaf.zip) · [SHA-256 checksums](SHA256SUMS)

The ZIP contains the same 13 files as `source/`. The [QA archive](QA/) and [Chinese audit notes](RECORD_zh.md) document the earlier r3 review copy.

## Build IR-v2

In Overleaf, upload the ZIP as a new project, set the compiler to **XeLaTeX** and use `main.tex` as the main document. The manuscript loads the numbered references directly from `references-ir.tex`. No BibTeX step is required. The source also includes `references.bib` for reference management.

The document uses Times New Roman when available and falls back to TeX Gyre Termes. Font and package differences may affect pagination.

To compile locally with Tectonic 0.17.0, run these commands from the repository root.

```sh
cd paper/source
mkdir -p ../build
tectonic --untrusted --outdir ../build main.tex
```

The result is `paper/build/main.pdf`. The first build may download packages. With a populated cache, add `--only-cached` for an offline build.

## Source files

- `main.tex` contains the main text, the document setup and part of the appendix.
- `main_matched_table.tex` contains the five-method comparison in Table 1.
- `appendix_cotta.tex`, `appendix_matched_controls.tex` and `original_temporal_diagnostics.tex` contain the additional comparisons and diagnostics.
- `figures/` contains the five figure PDFs.
