# CUG-JEPA manuscript

**CUG-JEPA: Continual Test-Time Adaptation of Latent World Models under Visual Condition Shifts** is a preprint by Siyu He, Zonghui Wang, Jinming Pan & Yefeng Yang (Zhejiang University). The 32-page IR-v2 PDF includes the references and appendices. The manuscript may change before publication.

## Task batches in r3

Section 4.1 defines a task by its shape and physical start and goal states. The primary evaluation covered 423 distinct tasks in 450 episodes per method. The additional batch excluded the tasks sampled with seeds 100 and 200. Six of its 90 tasks also occur in the five-seed primary batch (two per shape), leaving 84 new tasks. The additional evaluation reused seed 100.

Figure 3(c) shows the reversal in success rates. Section 5 counts every run once, including all 540 episodes per core method over 507 distinct tasks. Table B2 accounts for 135 primary runs plus 12 additional runs, giving 4,410 episodes in 147 runs. The matched reruns in Table 1 are reported separately.

## Availability

The public preprint includes author details and links to the code and project page. Read `CUG-JEPA.pdf` for IR-v2. The files in `source/` and `CUG-JEPA_r3_Overleaf.zip` build the earlier r3 version. See `SHA256SUMS` for the PDF and archive hashes. The files in `QA/` and `RECORD_zh.md` document the earlier r3 review copy.

## Build the earlier r3 PDF

Run these commands from the repository root with Tectonic 0.17.0.

```sh
cd paper/source
mkdir ../build
tectonic --untrusted --outdir ../build main.tex
```

The result is `paper/build/main.pdf`. The archived `paper/CUG-JEPA.pdf` stays unchanged. Tectonic runs BibTeX as needed. The first build may need network access to populate the TeX cache. For a populated cache, add `--only-cached` to the Tectonic command.

For a hosted LaTeX editor, upload the contents of `source`, keep the directory structure, select `main.tex` as the main document, and use XeLaTeX with BibTeX. The manuscript uses the TeX Gyre Termes, Heros, and Cursor fonts. Font and package versions can affect pagination.

## Source files

- `main.tex` contains the main text, the document setup and part of the appendix.
- `main_matched_table.tex` contains the five-method comparison in Table 1.
- `appendix_cotta.tex`, `appendix_matched_controls.tex` and `original_temporal_diagnostics.tex` contain the additional comparisons and diagnostics.
- `figures/` contains the five figure PDFs. `references.bib` contains the bibliography.

The manuscript uses the conference style and bibliography style, the `natbib` and `fancyhdr` packages, and the bundled math macros. The local files retain their original notices.

The r3 source pairs `natbib.sty` with its matching `natbib.dtx` from [TeX Live’s natbib 8.31b](https://ctan.org/pkg/natbib). Keep the pair together if distributing this bundled dependency.
