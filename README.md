# PhysVideo — Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics

[![arXiv](https://img.shields.io/badge/arXiv-2612.03471-b31b1b.svg)](https://arxiv.org/abs/2612.03471)
[![Project Page](https://img.shields.io/badge/Project-lixin.ai%2FPhysVideo-blue.svg)](https://lixin.ai/PhysVideo)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Authors:** Xin Li¹, Yuchen Xie¹, Hao Jiang¹, Wei Chow², Jia-Wang Bian¹, Chau Yuen¹  
**Affiliations:** ¹Nanyang Technological University · ²National University of Singapore  
**Paper:** [arXiv:2612.03471](https://arxiv.org/abs/2612.03471) · **Project Page:** [https://lixin.ai/PhysVideo](https://lixin.ai/PhysVideo)

---

This repository holds the released code behind the paper's measurements, simulations, and evaluation readouts:

- **Measurers** (`srm/measure*.py`, `srm/o3_quant.py`, `srm/centre_refine.py`,
  `srm/identity_check.py`, `srm/gate.py`, `srm/foreign.py`, `mnew/`). These read
  physical quantities off generated videos.
- **Simulated scene programs** (`srm/sim.py`, `srm/physspec.py`,
  `srm/physspec_chain.py`, `srm/geom35.py`, `srm/render_blender.py`). These turn a
  scene specification into a PyBullet trajectory, the hidden reference quantities
  and the control signals for the generator.
- **Scoring, selection and judge modules** (`srm/scorer.py`, `srm/tolerance.py`,
  `srm/exp001.py`, `srm/wmr_*.py`, `srm/wmreward.py`, `srm/judge_*.py`,
  `srm/render_change.py`).
- **Generator back ends** (`srm/render_wan.py`, `srm/render_cosmos.py`).
- **Measurer configurations** (`srm/m*.json`). The paper appendix refers
  to these by file name, and `srm/measure_ind.py` loads `m0.1.4.json` by name at
  run time. Do not rename them.
- **verl patches** (`patches/`). These are the three patches applied to verl 0.9.1.
- **VLM-selector prompts** (`agents/prompts*/selector_vlm*.md`). These are the prompts of the VLM selector, which is a
  comparison arm in the evaluation. No agent code is included.
- **Scene templates** (`data/physspec/t43_templates.json`). `srm/physspec.py` reads them to build the `t43train` split.
  The wordings were generated with a language model and then reviewed and frozen by the authors. If the file is
  missing, the split does not exist and the other splits are unchanged.
- **Unit tests** (`tests/`, `mnew/tests/`).
- **Evaluation and readout scripts** (`readouts/`, `analysis/`, `tools/`, `paper/tools/`). These are the
  evaluation/readout scripts included in this release. They read run outputs and print or write the numbers that the
  paper and appendix report. See "Evaluation and readout scripts" below.

This package does not include the agent and RL code, the baselines, any model
weights, the benchmark data (including the hidden reference answers) or run outputs.

## Third-party software

This package does not include any third-party code or weights, apart from the
two items listed in section 1 of `NOTICE`. You need to install each dependency
yourself and accept its license yourself. Our MIT license does not grant you any
rights to them. `NOTICE` lists every asset with its version and license.

Pay particular attention to these two:

- **CoTracker3 is CC-BY-NC-4.0, for non-commercial use only.**
  `srm/measure.py`, `srm/measure_ind.py` and `srm/measure_o3.py` import it.
- **Blender is GPL-3.0-or-later.** `srm/render_blender.py` runs inside Blender
  (bpy 4.5.14) through its Python API. We do not distribute Blender.

The code needs Python 3.12 or later. The main Python dependencies are numpy, scipy, opencv-python, Pillow, imageio,
imageio-ffmpeg, torch, transformers, safetensors, omegaconf, pybullet 3.2.7 and
vllm (for `srm/gate.py`). The measurers and the generator back ends also need the
model code and weights named in `NOTICE`: SAM 2.1, CoTracker3, Grounding DINO,
OWLv2, Qwen3-VL-8B, Wan2.2 Fun-A14B-Control with VideoX-Fun, and
Cosmos-Transfer2.5-2B.

## Paths and environment variables

Model and data locations are read from environment variables. The strings in
angle brackets, such as `<MODELS_ROOT>`, `<REPO_ROOT>` and `<RUNS_ROOT>`, are placeholders. Some
configuration files also contain them. Point them at your own copies:

| Variable | Meaning |
|---|---|
| `SRM_REPO_ROOT` | root of this package |
| `SRM_RUNS_ROOT` | root of the run outputs that the evaluation and readout scripts read (not included) |
| `SRM_MODELS_ROOT` | directory holding the model weights |
| `SRM_G1_LIST` | task list of the G1 split |
| `PHYSSPEC_T43_TEMPLATES` | template table of the t43train split (default: `data/physspec/t43_templates.json` in this package) |
| `SRM_COMMIT` | code version recorded in every output record (set it when you run from a copy without `.git`) |
| `SRM_COSMOS_CFG` | control file of the Cosmos back end |
| `SRM_SAVE_NOW_FILE` | signal file of the verl `save-now-signal` patch |
| `WMR_RULE` | WMReward selection rule (default `min`; `max_legacy` reproduces the pre-fix selection only) |

Variables that only one script reads are described in that script's docstring. `<MORPHEUS_DL_DIR>` stands for your
copy of the Morpheus code, and `<RUN_COMMIT>` stands for the commit of our code at run time (see "Release-only
changes").

The measurer configurations `srm/m-alt*.json` write the SAM 2.1 checkpoint as
`<MODELS_ROOT>/sam2.1-hiera-large/sam2.1_hiera_large.pt`. `srm/measure_alt.py` and
`srm/measure_alt_v21.py` replace `<MODELS_ROOT>` with `SRM_MODELS_ROOT` when they load a configuration.
Put the SAM 2.1 weights you download at that path, or edit the path in the file.

## Running the tests

The tests run on CPU and need numpy, scipy, opencv-python and pybullet. Run them from the package root:

```
python -m pytest tests mnew/tests        # the test_* functions
python -m tests.test_sim_analytic        # script: simulator vs closed form
python -m tests.test_fps                 # script: see below
```

`tests/test_fps.py` checks [2] and [3] compare against the hidden reference tasks in
`data/physspec/v1/hidden/{cal,selpool}`. Those are the benchmark's answers and are not part of this package.
Without them the script runs checks [1] and [4] only, prints which checks were skipped and exits with code 3.

The render part of `tests/test_render_projection.py`
(`python -m tests.test_render_projection --tasks LIST --renders DIR`) needs Blender renders. It prints SKIPPED for
each missing render and exits with code 3 when only some renders are missing and every rendered task passes the
tolerance check; with no render at all it stops with "no renders found" (exit code 1).

## Evaluation and readout scripts

The evaluation/readout scripts added in this release are in four places:

- `readouts/` and `analysis/`: the readouts behind the tables, figures and numbers in the text;
- `tools/`: scoring and readout scripts, one directory per experiment ID (`tools/expNNN/`, see "Notes on reading
  the code");
- `paper/tools/`: the scripts that turn readout files into the tables of the paper.

They read run outputs below `SRM_RUNS_ROOT` and files below `SRM_REPO_ROOT`. The run outputs are not part of this
package.

Two scripts print SKIPPED and exit with code 3 when the hidden answer keys are absent: tests/test_fps.py and
readouts/collchk/test_three_rater.py. tests/test_render_projection.py prints SKIPPED for each missing Blender render
and exits with code 3 when only some renders are missing and every rendered task passes the tolerance check; with no
render at all it stops with "no renders found"
(exit code 1). The other evaluation and readout scripts read run outputs that this package does not include; without
them they stop with an error, usually a missing-file error. Several of these scripts also exit with code 3 without
printing SKIPPED; there, code 3 means that a self-check failed. The hidden answer keys are left out of this package
by design.

The readout scripts of three analyses in the appendix section "Verifiers and agents" are not in this package: measurement selection under measurement error (Fig. S5, and the 67.3%, 62.3% and 58.2% quoted in the text), the comparison restricted to videos that are measurable and pass the gate, together with the tolerance sweep (97.4%, 69.1% against 58.2–64.0%, and the 5.0- and 10.6-point leads), and the Gemini 4 Argon whole-video comparison (48.8%, the 18.5-point gap and the 14% share). The values the appendix prints for them are exact expectations recomputed for the paper from the stored per-candidate scores, not the sampled values those scripts report.

The annotation site exports timestamps with a UTC+8 offset.

The directory `readouts/readouts/` repeats its name on purpose. It is the result of mapping the layout of our
repository onto this package, and several scripts locate their own files and each other through these paths, so we
kept it as it is rather than flatten it.

Five scripts read the source of another file in this package and slice, patch or run it. Keep these files together
and do not edit the parts that they match:

- `readouts/readouts/collchk/read_three_rater.py` executes part of `readouts/readouts/collchk/read_one_rater.py`.
- `readouts/readouts/post109/fig7_post109.py` executes a segment of `readouts/readouts/main_fig/select.py` with two
  input paths replaced. It prints the sha256 prefix of that segment. Comments inside the segment were cleaned up for
  this release, so the printed value differs from the one in our run.
- `tools/exp043/e43_sel300_malt_v2.py` executes `analysis/e43_sel300_two_rulers.py` with three lines replaced.
- `readouts/readouts/e098/read98.py` runs `tools/exp061/e61_readout_bf16.py`.
- `readouts/collchk/test_three_rater.py` runs `readouts/readouts/collchk/read_three_rater.py` and compares its output
  with a recorded run output that is not in this package.

### Judge models

Proprietary models were called through their official APIs. The calls behind the reported results were made between 2026-10-13 and 2026-10-16 for GPT-6.1 with low reasoning effort, on 2026-10-14 and 2026-10-15 for Gemini-3.8-Flash, and on 2026-10-15 and 2026-10-16 for Gemini 4 Argon; all dates are in UTC.
The open-weight judges (Qwen3.5-397B-A17B, Qwen3.8-27B and Qwen3-VL-8B) were run from their released weights;
`NOTICE` lists the revisions.

## Notes on reading the code

- Comments refer to internal specification and decision IDs, such as
  `EXP-0xx`, `D-xxx`, `PLAN §x` and `exp/queue/*.md`. These name the readout
  rules that we registered before each run. The documents themselves are not in
  this package. The experiment and decision IDs are also directory names and output paths in the code (for example
  `tools/exp043/`), so we kept them.
- A few strings are in Chinese on purpose. These are the judge prompts and their
  parsing keywords in `srm/judge_taskA.py`, `srm/judge_ab.py` and
  `srm/judge_adj.py`, and Wan2.2's own default negative prompt in
  `srm/render_wan.py`. They are the exact inputs our runs used. A translation
  would no longer reproduce our numbers, so we did not translate them.
- Some evaluation and readout scripts print or write report headings and labels in Chinese, or match Chinese
  keywords in their inputs: `analysis/e43_sel300_two_rulers.py`, `readouts/annot_e1/readout/e1_read.py`,
  `readouts/readouts/e109c/read109c.py`, `readouts/readouts/n1b_budget_trust.py`,
  `readouts/readouts/n2_cost_frontier.py`, `tools/exp003c/method_calibration.py`,
  `tools/exp003c/summary.py`, `tools/exp004/e4e_readout.py`, `tools/exp008/e8_readout.py`, `tools/exp019/readout.py`,
  `tools/exp032/e32_posthoc_resample.py` and `tools/exp045/t0/e45t0_readout.py`. These strings are part of the
  outputs and inputs of our runs, so we kept them as they are.

## Release-only changes

This package differs from the code that produced the paper's numbers in the
points below. **The numbers in the paper were produced with the code before
these changes.** **We have not verified that these changes leave the outputs
unchanged**, except for the checks marked *tested*. The changes that alter what a script prints or writes are
marked *changes output*.

1. **Package and names.** The Python package was renamed to `srm`. Imports,
   module paths and two guard literals follow the new name: the forbidden-import
   pattern in `mnew/tests/test_static.py` and the `sys.modules` assertion in
   `srm/o3_quant.py`. Environment variables and the verl patch markers now use the
   `SRM` prefix. Temporary directory and file prefixes were renamed the same way. *Changes output (module names and the `SRM` prefix in printed and
   written paths, messages and help texts).*
2. **Paths relative to the package root.** `srm/o3_quant.py` finds the package
   root instead of assuming our repository layout. The default path of
   `t43_templates.json` in `srm/physspec.py` and the data path in
   `tests/test_fps.py` are relative to the package root.
3. **Model path placeholder.** In `srm/m-alt-v1.json`, `srm/m-alt-v2.json`,
   `srm/m-alt-v2.1.json` and `srm/m-alt-v2-dev.json` the SAM 2.1 checkpoint path is
   written as `<MODELS_ROOT>/...`. `load_cfg` in `srm/measure_alt.py` and
   `srm/measure_alt_v21.py` replaces `<MODELS_ROOT>` with `$SRM_MODELS_ROOT`. The
   run version read the path literally. *Tested:* `m-alt-v1` and `m-alt-v2` load
   with the checkpoint path expanded to `$SRM_MODELS_ROOT/...`.
   The module-level model directory `MODELS` in `srm/measure.py`,
   `srm/measure_o3.py`, `srm/measure_alt.py` and `srm/measure_alt_v21.py`, and
   `G1_LIST` and `ROOT` in `srm/wmr_repro.py`, are read from `SRM_MODELS_ROOT`,
   `SRM_G1_LIST` and `SRM_REPO_ROOT`. The run version had absolute paths on our
   machines there.
4. **Skip branches in two tests.** `tests/test_fps.py` and
   `tests/test_render_projection.py` report missing data as skipped (see "Running the tests"). *Changes output (a SKIPPED line and exit
   code 3 when data are missing).* *Tested:* with the
   hidden reference tasks in place, `tests/test_fps.py` checks 120 tasks (maximum relative
   difference 1.24e-05) and exits with `ALL OK` and code 0.
5. **Comments.** Internal names were removed from the comments and docstrings of
   the Python files and from `mnew/TUNABLES.md`. Four short Chinese phrases in
   comments were translated into English. In the evaluation and readout scripts, 103 lines of Chinese comments and
   docstrings in 34 files were translated into English, and times of day were removed from comments, keeping the
   dates.
6. **Five measurer configurations.** After anonymization, five measurer
   configuration files in this package have a different sha256 from the run
   version. Putting the original strings back recovers the run version.
   "Configuration files" below describes how we did this and what we checked.
7. **Layout of the evaluation and readout scripts.** Our repository's code directory is the package root;
   `state/research_scratch/` became `readouts/` and `docs/analysis/` became `analysis/`, while `tools/` and
   `paper/tools/` keep their names. Paths inside the scripts follow this layout. *Changes output (paths in what the
   scripts print or write, such as the `script` field of output JSON and the source paths in the header comments of
   generated tables).*
8. **Paths in the evaluation and readout scripts.** Absolute paths on our machines were replaced by
   `SRM_REPO_ROOT`, `SRM_RUNS_ROOT` and `SRM_MODELS_ROOT`, with the placeholders `<REPO_ROOT>`, `<RUNS_ROOT>` and
   `<MODELS_ROOT>` as defaults. *Changes output (paths in printed and written strings and in default output
   locations).* In `tools/exp036/tmeasure_diag.py` and `tools/exp085/panels85.py` the temporary
   directory is now the system default instead of a fixed directory of ours. *Tested:* on our run data, these two
   scripts from this package write files byte-identical to the ones of our run.
9. **Two helper scripts.** The first line of `readouts/tab4_floor_ceiling/helper_scripts/external_397b/ex_sub.py`
   and `ex_ve.py` added a scratch directory of ours to `sys.path` so that they import `common.py` from there. It now
   reads `import sys`, and `common.py` is imported from the same directory. The `common.py` in that scratch
   directory is byte-identical to the one in this package.
10. **Code check in `readouts/readouts/e108g/read108g.py`.** The run version stopped when the sha256 of
    `srm/consts.py` or `srm/tolerance.py` differed from the run version. It now prints a warning and continues. In
    this package both files are byte-identical to the run version, so the warning does not appear.
11. **Skip branch in `readouts/collchk/test_three_rater.py`.** Without the hidden answer key it prints SKIPPED and
    exits with code 3. The run version had no such branch. *Changes output (a SKIPPED
    line).* *Tested:* without the key, it prints SKIPPED and exits
    with code 3.
12. **Commit IDs.** Commit IDs of our code were removed from comments and docstrings. Where a script prints or
    writes a commit ID, it now prints or writes `<RUN_COMMIT>`, for example in the `rows_commit` field of
    `analysis/e43_sel300_two_rulers.py` (and in the matching line that `tools/exp043/e43_sel300_malt_v2.py`
    replaces) and in the `malt_code` field that `tools/exp043/e43_sel300_malt_v2.py` writes. *Changes output.* Hexadecimal values that the scripts use were kept: the sha256 prefixes of input
    files are input checks, and the version labels of the annotation pages (such as `h300-v3-…`, `u125-…` and
    `collchk1-…`) select data.
13. **Printed wording.** In two strings that `readouts/readouts/n2_cost_frontier.py` writes, the name of our
    job-queue tool was replaced by a plain description (for example "GPU job-queue wait"). *Changes output.*
14. **Option labels and one file name.** Two option labels in our own notation were replaced by neutral names in
    what `readouts/annot_unmeas125/readout/u125_read.py` and `readouts/readouts/risk1115_replay/read_optionD.py`
    print ("fallback B" and "option D"). One message of `u125_read.py` was shortened, and `read_optionD.py` was
    renamed for this release. *Changes output.*
15. **Time zone labels.** Where `u125_read.py` prints the range of `answered_at` and in the `--help` text of
    `readouts/annot_h300_rules/readout_v3/h300_v3_read.py`, the time zone is now written as UTC+8. The values are
    unchanged. *Changes output (labels).*
16. **Names in printed and written strings.** In strings that the evaluation and readout scripts print or write
    (report lines, JSON fields such as `added_by`, `frozen_by` and `requested_by`, and the header comments of
    generated tables), names of people and of our internal work sessions, and two internal ticket numbers, were
    replaced by "the authors" or removed. The wording, grammar, punctuation or spacing that these replacements left
    behind was then fixed in four strings, in `tools/exp019/readout.py`,
    `readouts/annot_h300_rules/readout_v3/h300_v3_read.py`, `paper/tools/make_e080.py` and
    `tools/exp032/e32_posthoc_resample.py`. *Changes output.*

### Configuration files

24 of the 29 configuration files (`srm/*.json` and
`data/physspec/t43_templates.json`) are byte-identical to the run version. In
particular, `srm/m0.1.4.json` is unchanged, with sha256
`aefbb4abb40bfad6b7eb9430b6333b5c6e72a3ad27f7909ad99dd699f5eda717`.

Five files differ from the run version, each in exactly one string:

- In the four `srm/m-alt*.json` files, the value of the key `sam2_ckpt` starts
  with `<MODELS_ROOT>`. The run version has an absolute path on our machines in
  its place. No other byte changed.
- In `srm/m-o3-v2.json`, one module path inside `_note` changed with the
  package rename. No other byte changed.

| File | sha256 in this package |
|---|---|
| `srm/m-alt-v1.json` | `752ec657afd911d90b2374fb6e32e2f5b36fe93d7275677e81d4d98f4760b06a` |
| `srm/m-alt-v2.json` | `e47aa5b37acc4d06e24458f6f9fab585cf430a9a5f03808a8efcb6cf505cb99f` |
| `srm/m-alt-v2.1.json` | `9499ed83d4bd2acfd35df628d283f383ce2ab537b4277c3d1b442584f3889d5a` |
| `srm/m-alt-v2-dev.json` | `2a89ad466f086106cd2d9ada3ba433a10769043ef44b2bec6ed9144019a8482d` |
| `srm/m-o3-v2.json` | `bfb1c847eb8f6fea1dba404c859630446149897eeae4c125858255f034e39c67` |

These five configuration files differ from our original run copies only in the
machine-specific path placeholder (`<MODELS_ROOT>`) or the renamed package path
(`srm/centre_refine.py`); all numerical parameters and model revisions are
identical to those used in the paper.

`SHA256SUMS` lists the sha256 of every configuration file as shipped.

## Citation

If you find this work useful, please cite:

```bibtex
@article{li2026physvideo,
  title   = {Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics},
  author  = {Li, Xin and Xie, Yuchen and Jiang, Hao and Chow, Wei and Bian, Jia-Wang and Yuen, Chau},
  journal = {arXiv preprint arXiv:2612.03471},
  year    = {2026}
}
```

## License

Our code is released under the MIT License (`LICENSE`). Third-party material keeps
its own license (`NOTICE`).
