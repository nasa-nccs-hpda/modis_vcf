# Changelog: MODIS-VCF Python code (modis_vcf)

Changes to the Python MOD44B (PGE61) code since the start of the 2026 development work, newest first. Each entry says what changed,
why, and **whether product values change**. "Exact" means proven identical to the previous version (dailies and composites byte for
byte, metrics and map layers by value) on the named tiles. Commits are on branch `mcarrol2/dev` of
`nasa-nccs-hpda/modis_vcf` (named `mcarrol2/v1.2.0` until 2026-10-19), which starts from `develop` at `b83e302` (2025-07-18). The
version tags are development milestones on this branch, not releases of the repository: what is released is decided by the
repository owner through a pull request into `develop`. Evidence is in the development reports
(the project's `Reports/` folder; a snapshot up to 2026-10-19 is in `docs/reports/` at tag `v1.5.1`).

Version names: v1.0.0 is the first product version. Later versions are cumulative. A version tag marks the code; the models of a
version are fitted with the recipe given here. Maintained with every code commit (see the end of this file).

---

## Unreleased

- **Docs: release files are on the v2.0.3 release (2026-12-11; hash filled in by the next commit).** No code change. The pooled bare
  model from dailies (`pctbare_pooled_dailies_2000-2025_v2.0.2.tar.gz` and both `.sha256` files) and the MODAPS tile lists
  (`All_Tiles_MOD44W_2000-2025.txt`, 318 tiles; `Rule_Tiles_v15_v17_MOD44W_2000-2025.txt`, 27 tiles) are attached to the
  [v2.0.3 release](https://github.com/nasa-nccs-hpda/modis_vcf/releases/tag/v2.0.3). README.md, docs/RUNNING.md and the v2.0.2 entry
  below pointed to a v2.0.2 release, which was never made (v2.0.2 is a tag only); they now point to v2.0.3. File names unchanged.

## v2.0.3 (tag `v2.0.3`, 2026-12-10, branch `mcarrol2/v2.0.0`): guards from the review of PR #16

**No change to products** (guards only; exact). Six cases found in review (PR #16), each a run that is stopped and restarted
differently, or a command used out of its order; each now stops with a message instead of giving wrong or misleading output:
1. **A MOD44C root reused for dailies:** `buildTile` refuses a tile-year root that already holds composites or metrics with no
   record of a dailies build, and `Metrics` refuses a root whose source does not match the run's input (dailies run on a MOD44C
   root with cached composites / metrics, or a MOD44C run on a dailies root). Before, cached MOD44C metrics could be read beside new
   dailies composites.
2. **A keys build restarted with another manifest:** `buildTile` records the request (`composites.request.json`: input, product,
   sensors, options, keys) before any worker starts; a restart resumes only the same request. Before, periods built at the old
   label pixels were kept and the new manifest was recorded for the whole tile.
3. **Keys-mode composites in a stand-alone map:** `VcfPredict` refuses them (the year driver already did).
4. **A cleaned root reported as built:** `buildTile` checks that every period's composite files exist before returning "already
   built" (the year driver's clean-up keeps `composites.json`).
5. **A lone Aqua GA file:** `aquaAvailable` needs a day with all three Aqua files (GA, GQ, TBGA of the same tile and day) before
   a year is made MCD44B. The rule "Aqua dailies for the year -> every tile MCD44B" (lead 2026-11-19) is unchanged.
6. **`--product` mismatch:** checked before prediction, not after the layers (GeoTIFFs) are written.

Also `ProductType.noInput`; the files write version 2.0.3 (PGEVersion / LocalVersionID, composites.json code tag; the tag is not
part of the request, so v2.0.2 roots stay valid). Tests: `tests/test_Guards.py` (13) and
`test_aqua_available_needs_a_complete_day`. Four earlier tests encoded the old behaviour and now follow the new rules: the two
`test_aqua_available*` and `test_YearRun.py::test_dailies_settings` use complete Aqua days (a lone GA file is checked to stay
MOD44B), and `test_DailiesNoMod44c.py::test_cached_composites_read_without_input` marks its root as built from dailies (an
unmarked root is checked to be refused).
Evidence: unit tests 123 passed, 64 skipped (C6.1 / integration); the new guard tests fail on v2.0.2. Exactness check
`AT_v203_guards_20261210` (ngaproc202, 2026-12-10, VERDICT PASS) against the v2.0.2 stand-alone check run, h12v09 2010: a finished
v2.0.2 root is reused unchanged (composites.json, every metrics file); a MOD44C run on it stops with the new message; its map equals
v2.0.2 on all 7 GeoTIFF layers and 11 .h5 datasets (only GranuleID, version and production time differ); a fresh build gives the
same 208 composite and diag files byte for byte, and its request file is removed.

## v2.0.2 (tag `v2.0.2`, 2026-12-09, branch `mcarrol2/v2.0.0`): keys mode for training composites; near-empty daily files

**No change to products** (keys mode is off unless asked for). For the pooled bare model from dailies (lead 2026-11-19), the
compositor can build its composites only at the label pixels of a training manifest:
- `DailiesComposite.composite(keys=...)`: each day is read whole, then cut to the keys before the per-pixel work; the outputs are
  full-tile files with fill elsewhere (bands FILL, qa / cloudfb 0, fbclass -1), so the metrics step is unchanged. Not with otherOrbit
  or diag.
- `TileComposites.buildTile(keysManifest=...)`, `keysFromManifest`, `keysInfo` (recorded in composites.json); year spec
  `"compositeKeys"` (splits only: no mapTiles, every fitted model `splitOnly`, Terra only); `makeComposites --keys`.
- Tests: `tests/test_DailiesKeys.py` (8 tests: keys mode = full mode at the keys on synthetic days, four option sets). 105 passed.
- **Fix (2026-11-25, `b906ab5`): a day with no compact `_c` datasets no longer crashes `readDay`.** C7 daily
  files of a near-empty day (Terra h31v09 2026 DOY 008, reprocessed 2026-11: 6 of 1.44 M 1 km pixels observed) carry no `<name>_c`
  arrays, because no pixel has a second observation; `readDay` read `BAND31_c` unconditionally (KeyError). New `compact()` returns an
  empty array then, and `Pick1km.take` already uses layer 1 or fill. **Exact** for every file with `_c` arrays (h31v09 2026-01-07 and
  01-09: all readDay fields identical to `4300f16`). Test `test_compact_missing_is_empty`. Found in the pooled bare dailies run
  (Reports/composite_eval/Pooled_Bare_Dailies_Results.md).
- Evidence on real data: `FullRuns/AT_pooledbare_dailies_20261119/gates` (2026-11-19, 4 / 4 PASS, `VCF_MOD44_DIR` unset): 2019 h16v02
  (10,000 keys) and h20v06 (170,067 keys): G0 composites = the B2 composites at every key (8 bands x 8 periods, qa, cloudfb,
  fbclass), fill elsewhere; G1 the 21 bare predictors at the B2 bare split's keys = its xTrain / xTest rows (h16v02 8,014 / 1,986,
  h20v06 136,045 / 34,022). Per-pixel work per period 0-5 s (full mode about 15 min); a period is now read-bound, 4-9 min.
- **Pooled bare model from dailies (model, not code; lead adopted P26-D 2026-11-25, release file 2026-12-09):** for runs with
  `"input": "dailies"`, `pctbare_pooled_dailies_2000-2025_v2.0.2.tar.gz` (1.9 GB; unzips to the 5.0 GB `.tar`) is attached to the v2.0.3 release (there is no v2.0.2 release page): the v1.9.0 recipe
  (35 bare tiles, labels 7.0.1, 21 predictors, pooled split seed 0, rf 60 / sqrt / leaf 1 / seed 0, compact forest) on B2 dailies
  composites, years 2000-2025. Arrays copied byte for byte from the evaluated model. `"input": "mod44c"` keeps the v1.9.0 model. Evidence:
  the project's Reports/composite_eval/Pooled_Bare_Dailies_Results.md and P26D_TimeSeries_Results.md (6 tiles x 2000-2025, as stable
  as the v1.9.0 model). docs/RUNNING.md (pooled bare model) gives the checksums and the spec lines.
- **The split of a dailies year never opens MOD44C (fix, 2026-12-09, db47c55).** `trainingManifest build`
  built the MOD44C product type in every case, so a dailies split failed unless `VCF_MOD44_DIR` was set (our runs pointed it at an
  empty folder), contrary to the docs. New option `--input {mod44c,dailies}` (default `mod44c`, unchanged), as on `makeMetrics` and
  `vcfPredict`; the year driver passes `--input dailies` on dailies years. **Exact** (the split reads the same metrics files). Tests:
  `test_split_commands_pass_input`, `test_split_cli_dailies_needs_no_mod44_dir`.
- **Dailies in the LAADS folder layout (2026-12-09, 8113c5f).** `findDaily` and `aquaAvailable` also read
  `<dailies>/<PRODUCT>/<year>/<doy>/<file>`, besides `<dailies>/<PRODUCT>/<year>/<file>`; with both, the newest file name wins.
  **Exact** for the old layout (3,285 lookups on the 2010 dailies: same files). Tests: `test_find_daily_both_layouts`,
  `test_aqua_available_laads_layout`.
- **Docs: running without the year driver (2026-12-09).** RUNNING.md section B gives the training and prediction phases with the
  command-line tools alone, for dailies (B1) and MOD44C (B2) input (MODAPS runs its own scripts; the MOD44C route was checked on
  2026-11-25); dailies gaps; measured composite + metrics cost and the scheduler memory note.
- Evidence for the dailies stand-alone route: Reports/project/v2.0.2_Standalone_Route_Check_Plan.md: check run 2026-12-09/10 (2010,
  h12v09 / h12v01 / h20v06) **PASS** - composites, metrics, split, tree model, release-file bare model and all map layers identical
  to the driver run; only version / time attributes and the bare model name in InputDataProducts differ.
- **Version in the files:** PGEVersion / LocalVersionID and the composites' `composites.json` code tag say 2.0.2 (lead 2026-12-09).
  Metadata only; no value changes.

---

## v2.0.1 (tag `v2.0.1`, 2026-11-19, branch `mcarrol2/v2.0.0`): dailies runs never read MOD44C

**Values exact.** With `"input": "dailies"`, v2.0.0 still opened the MOD44C product type in the metrics and map
steps, so `VCF_MOD44_DIR` had to be set to an existing folder. Worse, if a composite or metric input was missing from the metrics
folder, the MOD44C code would have rebuilt it from MOD44C (mixing inputs), or, with no MOD44C file, used an empty day (10000) with
only a warning, because a missing granule is a `RuntimeError` that the MOD44C path turns into an empty day.

- `ProductType` / `ProductTypeMod44` take `noInput=True`: the period calendar only, no input folder; `findFile` then raises the new
  `NoMod44cInput` (deliberately not a `RuntimeError`, so it is not swallowed).
- The year driver uses it for dailies metrics and passes `--input dailies` to the map step; `view/vcfPredict.py` and
  `view/makeMetrics.py` take `--input {mod44c,dailies}` (default `mod44c`, unchanged).
- `VCF_MOD44_DIR` is no longer needed for dailies runs; it stays required for `"input": "mod44c"`.
- Tests: `tests/test_DailiesNoMod44c.py` (5 tests). 97 passed.
- **Version in the files:** PGEVersion / LocalVersionID and the composites' `composites.json` code tag say 2.0.1 (lead 2026-11-19).
  Metadata only; no value changes.
- Evidence: `FullRuns/AT_v201check_20261119` (2026-11-19, 4 / 4 PASS): h09v05 dailies with `VCF_MOD44_DIR` **unset**: composites = B2
  byte for byte (G1b), maps = B2 maps and = the v2.0.0 gate maps by value (G4b, G4c); h09v05 `"input": "mod44c"` maps = v1.9.0 (G3).

---

## v2.0.0 (tag `v2.0.0`, 2026-11-19, branch `mcarrol2/v2.0.0`): composites from C7 dailies, optional Aqua fill (MCD44B)

**Input change; product values change by design.** A separate delivery from v1.9.0 (lead 2026-11-19); v1.9.0 is unchanged.

- **Composites from dailies (default input).** The metrics step can build its 8 composites from the C7 daily surface reflectance
  (MOD09GA + MOD09GQ + MODTBGA, first layer) instead of reading MOD44C, with the Aqua-Terra Experiment's **B2** rules
  (`model/DailiesComposite.py`, `model/TileComposites.py`; command line `view/makeComposites.py`):
  - good days: B1 tests, with sun limit 72;
  - fallback: least-bad days, F1 to F4, with the v1.9.0 NDVI / NIR guard on F3;
  - polar night: filled with 16000.

  The year spec must now say `"input": "dailies"` (with `"dailiesDir"`) or `"input": "mod44c"`, and a spec without it stops
  (lead 2026-11-19). `"input": "mod44c"` is v1.9.0's path unchanged.
- **Aqua fill (option, off by default; spec `"aquaFill": true`).** Aqua good days (MYD09GA / GQ / MYDTBGA) fill Terra pixels with no
  good day in a period (`model/AquaFill.py`; no offset adjustment; only where Aqua Band 6 is valid).
  - The products are then **MCD44B**: file name, grid `MCD44B_250m_GRID`, root metadata, and an eighth layer `Aqua_Fill` (one bit
    per period) with the attribute `AquaFillPercentLand`.
  - Every tile of such a run is MCD44B. If there are no Aqua dailies for the year, the run is Terra only (MOD44B) with a warning.
  - The MCD44B names are provisional until MODAPS supplies the MCD44B MCF; there is no DOI yet.
- **Diagnostics optional** (spec `"compositeDiag"`, `makeComposites --diag`; off by default, lead 2026-11-19): only fbclass, Aqua
  b6_n, the merge's fill_src and summary.json are written unless asked (the full set is about 7 GB per Aqua-fill tile).
- **Version in the files:** PGEVersion / LocalVersionID now say 2.0.0 (v1.9.0 still wrote 1.7.1). InputDataProducts of a dailies
  map lists one entry per daily product (file count, first and last file name).
- **Sensors are descriptions** (`model/Sensor.py`: Terra, Aqua), so another sensor (e.g. VIIRS) can be added without changing the
  compositing rules.
- **Composite options**, all off by default (`CompositeOptions`): C2 other orbit, C3 F2 aerosol-first, F3 single day, no F3 guard,
  B0 rules, no polar fill. Each reproduces its experiment switch.
- **Rules that apply only to MOD44C** are left out for dailies composites: zenith-only NDVI on the Greenland tiles and the low-sun
  cache guard (the compositor clamps low sun itself). The cloud-fallback tree blend is allowed only with `"input": "mod44c"`.
- **Models:** the tree model is fitted every year, as in v1.9.0: on Terra composites for MOD44B and on Aqua-fill composites for
  MCD44B. Non-vegetated uses the v1.9.0 pooled bare model until a pooled model from dailies is fitted (done: v2.0.2).
- **Evidence:** exactness gates against the Aqua-Terra Experiment runs, `FullRuns/AT_v200gates2_20261119` (2026-11-19, 38 / 38 PASS):
  Terra composites = B2 and Aqua-fill composites + diagnostics = the Aqua fill run, byte for byte on the 7 standard tiles; maps equal
  the runs' maps; `"input": "mod44c"` = v1.9.0 byte for byte (h09v05, h12v09); each composite option reproduces its experiment
  switch. The no-Aqua fallback is covered by a synthetic unit test. Unit tests: 92 passed.
- **Docs:** README, ALGORITHM (section 4a, the dailies rules; MCD44B file), BUILD (the dailies folder) and RUNNING (cost per
  tile-year, notes for MODAPS) describe v2.0.0. The docs of `mcarrol2/dev` after v1.9.0 (below) are merged in. Known wart:
  `VCF_MOD44_DIR` must still be set with `"input": "dailies"` (fixed in v2.0.1).

---

## Docs after v1.9.0 (branch `mcarrol2/dev`, merged into `mcarrol2/v2.0.0` 2026-11-19 and 2026-12-09)

### Tile lists for the training manifests (docs only, 2026-11-25, `3331a06`)

**No code or value change.** `docs/RUNNING.md` (step 1) named `tree_tiles.txt` / `bare_tiles.txt` without saying they are lists the
user makes, so they read as missing files. The lists now ship as `docs/tree_tiles.txt` (63 tiles) and `docs/bare_tiles.txt` (35),
made from the tile ids in the label archive `VCF_training_labels_7.0.1.tar.gz`; the tree list equals the tile set of the archive's
2019 tree manifest. Step 1 now gives the bare command in full, describes the file format, says that a product year needs only the
tree manifest, and explains `--version` (a free-text label; the example now says `v1.9.0-2021`).

### DOI for v1.9.0 (docs only, 2026-11-13, `1645a62`)

**No code or value change.** The v1.9.0 tag is archived on Zenodo, DOI [10.5281/zenodo.24174799](https://doi.org/10.5281/zenodo.24174799). README shows the DOI badge and a "Citing" section.

### Download location of the labels and the pooled bare model (docs only, 2026-11-12, `8f8b230`)

**No code or value change.** The label archive (`VCF_training_labels_7.0.1.tar.gz`, with its `.sha256` and `MANIFEST.csv`) and the
pooled bare model are now attached to the v1.9.0 GitHub release, so the code can be run without access to the development system.
The model is delivered gzipped, `pctbare_pooled_2000-2023_v1.9.0.tar.gz` (1.8 GB, under GitHub's 2 GiB file limit; SHA-256
`1b100aac...4d98`); it unzips to the unchanged v1.9.0 archive (SHA-256 `695b3e95...f601c`, checked). README, RUNNING (download,
check and unpack steps) and TRAINING_LABELS point to the release.

---

## v1.9.0 (tag `v1.9.0`, 2026-11-11): the pooled bare model, a code review, unit tests

**Model change (non-vegetated only); the code is exact.** The non-vegetated layer uses one delivered model for every year, the
**pooled bare model**, fitted once on the bare labels with predictors from all 24 years 2000-2023, in place of a bare model fitted each
year (chosen by the project lead, 2026-11-10). It is delivered as `pctbare_pooled_2000-2023_v1.9.0.tar` with SHA-256 checksums; the year driver
checks them before its first task (`docs/RUNNING.md`). The tree cover model and the cloud-fallback tree model are still fitted
every year, with the v1.8.0 recipe.

- **Why:** bare models fitted on single years moved from year to year in ways that are not on the ground: on 15 problem tiles,
  their year-to-year change was 2.14 points per year more than C6's over 2000-2020. The pooled model brings that to 0.82, with no
  control tile clearly worse. A single fixed 2019 model applied to every year gave 1.32 and made the control tiles less
  stable, so pooling the years, not only using one model, is what helps.
- **Cost:** the held-out MAE, which is a guard here and not a decisive score, is 1.25 points higher than the own-year fits. That is
  expected, because the same-scene held-out rewards a model fitted on that year. Pure desert in Arabia reads below 100 (a documented
  limitation).
- **How the delivered model was made and checked:** the package's builder reproduces the evaluated pooled split byte for byte
  (`view/buildPooledSplit.py`). The fit reproduces the evaluated compact arrays and 66.7 million test predictions. Through the year
  driver, the delivered archive gives 0 raw-bare differences on a full tile.
- **Code:** a review for delivery (commits below):
  - testing-only modules moved to tag `optional-modules-v1.8.0`;
  - no default folders and no product-rule switches;
  - the cloud-fallback and bare-priority names;
  - docstrings throughout;
  - synthetic unit tests on x86 and arm64.

  Against v1.8.0 on 4 standard tiles (889 files), the whole branch gives 0 differences.

### Documentation for v1.9.0 (2026-11-11; the commit tagged `v1.9.0`)

**Exact (documentation only).**
- README, ALGORITHM, RUNNING, BUILD and TRAINING_LABELS are updated for v1.9.0:
  - the pooled bare model: how it was made (ALGORITHM section 6), the archive and its checksum, and the spec with a `fixed` bare
    model (RUNNING);
  - the product as one Collection 7 `.h5` file per tile and year;
  - the input collection default `7`;
  - pytest in the environment.
- The README quick start runs the unit tests.

### Unit tests: one `tests/` folder, synthetic tests for every product step (2026-11-11; `7f2b968`)

**Exact (tests and documentation only; no product code changes).** Decision Q-R2 (full version).

- **Layout:** the tests are in `tests/` at the repository root, with `pytest.ini` (test paths, an `integration` marker), so
  `python -m pytest` runs them from the root. The move of the old tests from `model/tests/` and the removal of the outdated
  `test_VcfPredict.py` were committed by mistake in `ad8b086` (staged at the time; renames only). `pytest=8.3.3` is in
  `environment.yml`; it was added to both environments with `--freeze-installed` (7 packages added, none changed).
- **Synthetic tests (75; about a minute; no input data):** `tests/synthetic.py` writes fake C7 MOD44CH / MOD44CQ files of a 6 x 6
  pixel tile for a whole processing year. New test files cover:
  - compositing and QA, the low-sun substitution, missing inputs, metrics and the product predictor lists;
  - the C-mirror predictors (`test_CMirrorMetrics.py`), against a per-pixel copy of the C code's loops in `make_metrics.c`;
  - training manifests, the pooled bare split and compact forests;
  - the cloud-fallback composites and tree blend;
  - the map rules (sum cap, v00 rule, water codes, bare-priority rule, rule tiles), the C7 product file;
  - the year driver (task graph, spec checks, fixed-model checksums).

  They pass on x86 and on arm64.
- **Integration tests** (the earlier tests that read real ADAPT inputs) are marked `integration` and run only with
  `VCF_INTEGRATION=1`. On Collection 6.1 inputs, 64 pass.
  - **Retired:** 20 test_Metrics tests of metrics no product model uses. They used a `getMetric` API that the code had replaced in
    2024, so they were already failing on `develop`.
  - **Updated:** testValues (an argument the file reader no longer takes) and testSortByThermal (expected value 31709, the mean of
    the two QA-passing inputs; its h12v02 half, which had never run, removed).
- Evidence: development reports V190_Integration_Tests_Results.md and V190_Exactness_Commits1to4_Results.md.

### Known input gaps documented (2026-11-11; `3125640`)

**Exact (documentation only).** `docs/RUNNING.md` has a new section, "Known input gaps (expected; not processing failures)". It
covers the polar-night MOD44C gaps on rows v00 and v01 (tiles, dates, the log lines and how the composites handle them), h18v14
without MOD44W (skipped, listed in `status/skipped_no_mod44w.txt`) and the rule tiles in rows v15-v17. These cases are not to be
counted as failures. ALGORITHM section 8 points to it.

### Readability of the year driver's docstring; internal item codes removed (2026-11-11; `ad8b086`)

**Exact (documentation only).** `model/YearRun.py`'s module docstring rewritten as sections (markers, task table, cloud-fallback
tree model, timing, spec keys); development item codes (such as S7, Q3, D5) removed from comments in YearRun, TrainingManifest and
CloudFallback; ALGORITHM names the low-sun mode as `le0`.

### Docstrings for every production module and public class and function (`df9605f`, 2026-11-11)

**Exact (documentation only, plus the removal of four unused methods).** Decision 109 (Q-R3): a module docstring in every production
module and a docstring on every public class and function (26 files; private helpers keep their comments).

- Descriptions that sat in the original code's header comments were moved into the docstrings (the `# --- name ---` separators stay);
  the original authors' TODO notes stay as comments.  The rest were written from the code.
- Corrected on the way: stale references to the removed MOD09A1 input; a misleading "cached" description of the dailies (they are
  written only with `VCF_WRITE_DAILIES`); the band set of the metrics (Band_1-7, Band_31 and NDVI); the UnsortedMonthlyBands count
  (72 bands, not 96); `model/CloudFallback.py`'s description of the v1.4.0 script it follows.
- **Removed: `ProductTypeMod44.getCloud`, `getShadow`, `getAdjacency`, `getAerosol`** (never called; `getAdjacency` and `getAerosol`
  read MOD09 bit positions, 13 and 6-7, which in the MOD44C state word are not adjacency and aerosol).  The QA mask the product
  uses (`createQaMask`: bits 0-1, 2, 6 and 15) is unchanged and is now documented with the MOD44C bit names.
- Checked: the code of every changed module, docstrings aside, is identical to `600e4f4` except for the four removed methods; every
  module imports; `--help` of every command.

### Pooled bare split builder, fixed-model checksums, split-only years (`600e4f4`, 2026-11-11)

**Exact for existing runs (new options only).** For the pooled bare model (2000-2023), which v1.9.0 delivers as a ready-made model.

- `model/PooledSplit.py` + `view/buildPooledSplit.py` (new): the pooled bare model's training table from the per-year bare splits
  (keys and labels identical in every year, fatal otherwise; each row's predictors from one year, dealt evenly per tile x label bin,
  seed 0), `pooled_split.json` with years, seed, predictors and SHA-256 of outputs and sources, and a `check` (sampled rows equal their
  year's row, strata even, checksums). **Proof:** on the 24 v1.8.0 bare splits it gives the split the delivered model was fitted on
  byte for byte (xTrain, yTrain, keysTrain, assign; 11,104,177 rows), 195 s on one node.
- `YearRun`: a ready-made model may name a SHA-256 file (`"fixed": {..., "sha256": <file>}`); `run` checks every file of the model
  and its top-N file before the first task and stops on a mismatch or an unlisted file.
- `YearRun`: `"splitOnly": true` on a fitted model builds its split without a fit (no `mapTiles` allowed), the first step of
  rebuilding the pooled split.
- Docs: RUNNING "The pooled bare model (a ready-made model)" (spec, checksum, rebuild steps); README layout.

### BP10 renamed the bare-priority rule, in its own module (`95d7b15`, 2026-11-11)

**Exact (same rule; the new function gives identical layers and counts to the old one on 4 million random pixels, including
water / outside codes).** Name decided by the project lead (2026-11-11). The rule sat in the blend module only because both came from
the v1.4.0 blend scripts; it applies to every tile and has nothing to do with the cloud fallback.

- `model/BarePriority.py` (`apply`; constants `BARE_FULL = 100`, `TREE_MIN, TREE_MAX = 1, 9`), documented: what it does, why (without
  it the sum cap lowers a fully confident bare value to make room for a few percent of tree-model noise on deserts, ice and rock),
  what it leaves alone (tree >= 10, water, outside projection). `CloudFallbackBlend.bp10` removed.
- `vcfPredict.py --noBp10` -> `--noBarePriority` (testing only); `VcfPredict(bp10=)` -> `barePriority=`; the `<tile>-<year>-chain.json`
  key `bp10` -> `barePriority`.
- Docs: ALGORITHM section 7 rule 5 rewritten; RUNNING; README layout.

### Renamed: cloud-fallback composites, cloud-fallback tree model, cloud-fallback tree blend (`9f29f50`, 2026-11-11)

**Exact expected (names only); proven by the v1.9.0 exactness check.** Clearer names for what the parts are (project lead,
2026-11-10). Clean break: the old names are not accepted.

| Old | New |
|---|---|
| V4r composites, `model/V4r.py` | cloud-fallback composites, `model/CloudFallback.py` (`python -m modis_vcf.model.CloudFallback build / compose`) |
| blend A partner (spec key `partner`, tasks `split:partner`, `fit:partner`, `models/partner/`) | cloud-fallback tree model (`cloudFallbackTree`, `split:cloudFallbackTree`, `fit:cloudFallbackTree`, `models/cloudFallbackTree/`) |
| blend A, `model/BlendA.py` | cloud-fallback tree blend, `model/CloudFallbackBlend.py` |
| `vcfPredict.py --partner`, `--partnerTopN`, `--partnerMetricsDir` | `--cloudFallbackTree`, `--cloudFallbackTreeTopN`, `--cloudFallbackMetricsDir` |
| `trainingManifest.py accept --partner` | `accept --cloudFallbackTree` |
| run folders `Python/v4r`, `out/v4r_counts`; files `<tile>_v4r_used_count.npy`, `_v4r_periods.npz`, `_v4r_build.json` | `Python/cloudfallback`, `out/cloudfallback_counts`; `<tile>_cloudfallback_used_count.npy`, `_cloudfallback_periods.npz`, `_cloudfallback_build.json` |
| spec `workers.v4r` | `workers.cloudFallback` |

- A spec that still uses `partner` or `workers.v4r` is refused with a message naming the new keys (it would otherwise run without
  the blend).
- Checked: the year driver's task list, dependencies and every task command for all 319 tiles of 2019 are identical to the
  previous commit's (old spec there, renamed spec here) apart from the names.
- The "borrowed" form reads the counts of another run by the new file names; counts written by earlier versions use the old names.
- Docs (README layout, ALGORITHM section 7, RUNNING steps and spec, BUILD) use the new names (`99af9db`).

### Input folders required, collection 7 default, no rule switches (`5ac3a71`, 2026-11-11)

**Exact for runs that set the input folders (product values unchanged); how a run is configured changes.**

- **No default input folders.** `model/Settings.py` no longer falls back to NCCS ADAPT paths: `VCF_MOD44_DIR` and `VCF_MOD44W_DIR`
  must be set (or the folder passed, e.g. `vcfPredict.py --modisDir`), and a step that reads an unset one stops with an error
  naming the variable. The ADAPT locations used in development are listed in the project's reports, not in the code.
- **`VCF_MOD44_COLLECTION` defaults to `7`** (was `61`). Set `61` to reproduce v1.7.1.
- **Product-rule switches removed:** `VCF_ZENITH_NDVI` (the zenith-only NDVI rule always applies on its Greenland tiles) and
  `VCF_LOWSUN_TILES`. `VCF_LOWSUN_T` / `VCF_LOWSUN_LE0` are now internal only: they carry the `--lowSun` mode to the composite workers,
  and the entry points set them every time (`le0` when `--lowSun` is not given), so values set by hand are replaced. Unused
  `LowSun.configureFromArgv` removed.
- Kept and documented (diagnostics): `VCF_WRITE_DAILIES`, `VCF_COMPACT_MMAP`, `VCF_LOWSUN_CHECK`; table in `docs/RUNNING.md`
  (Environment variables), BUILD section 3 updated.

### Dead code, internal references and usage examples (`c00aca9`, 2026-11-11)

**Exact (no code change: the parsed code of every changed module is identical, comments and docstrings aside).**

- Commented-out code deleted (`Metrics.py`, `VcfPredict.py`: earlier NDVI, threshold, median-loop and GPU / cuML versions).
- Comments that cited development report files now give the reason in a line (`BandDayFile`, `CompactForest`, `Metrics`,
  `VcfPredict`); the `BaggingRegressor` alias in `VcfPredict` is described as what it is (type hints only).
- Usage examples in `view/makeMetrics.py` and `view/vcfPredict.py` use placeholders instead of another user's folders.
- `.gitignore`: a short project list in place of the generic Python template.

### Testing-only modules removed from the branch (`780884a`, 2026-11-11)

**Exact expected (only code the production run never reaches is removed); proven by the v1.9.0 exactness check after the renames.**
The branch now holds only the production chain, so the MODAPS team sees what they run. Everything removed is kept at the annotated
tag `optional-modules-v1.8.0` (on `41de034`, the last commit holding it).

- **Removed:** the Monte Carlo predictor search (`model/MonteCarloSim.py`, `MonteCarloSimGpu.py`, `MasterTraining.py`, `Trial.py`,
  `TrainingType.py`; `view/monteCarloSim.py`, `monteCarloSimGpu.py`, `monteCarloSimGpuFinalFit.py`); the MOD09A1 input
  (`model/ProductTypeMod09A.py`, `makeMetrics.py --productType MOD09A` and `--mod09Dir`, `VCF_MOD09A1_DIR`); the XGBoost and HGB
  fits in `view/fitAltModel.py` (`--algo rf` remains, the only choice); `environment-optional.yml`; the tests of those modules and
  their 25.7 MB of sample training files; the MOD09A1 parts of `test_BandDayFile`, `test_CompositeDayFile` and `test_Metrics`.
- **Kept, although first listed for removal:** `model/CMirrorMetrics.py` and `model/CAttributes.py`. The product predictor lists
  use them (tree 40 of 64 predictors, non-vegetated 6 of 21), so they are part of the production chain.
- Docs: README layout, BUILD environment and test lists.

### Metrics GeoTIFFs written with lossless ZSTD compression (`41de034`, 2026-11-06)

**Exact (values unchanged; the files' bytes change).** `model/Metrics.py` writes the `3-Metrics/*.tif` files with
`COMPRESS=ZSTD, ZSTD_LEVEL=1, PREDICTOR=2, TILED=YES, NUM_THREADS=4` (was uncompressed, `BIGTIFF=YES` only). The 256 x 256 tiles
match the package's 256-line block reads.

- **Why:** a full 24-year run of the 35 bare training tiles took 6.9 TB of uncompressed metrics; compressed, 3.05 TB (2026-11-06).
- **Speed** (one tile-year, 20 files, ngaproc201): write 16 s vs 24 s uncompressed, read 14 s vs 8 s, size 0.44. The default ZSTD
  level (9) on one thread was 7.8x slower to write for the same size (0.43), so level 1 with 4 threads was chosen (project lead,
  2026-11-06).
- **Proof:** v1.8.0 (`d51bbeb`) vs this change on h21v07 and h12v02, full year (metrics, v4r partner step, maps .tif and .h5):
  - 2-Composites identical byte for byte;
  - 3-Metrics, v4r metrics and every map layer identical by value;
  - .h5 datasets identical; the only attribute difference is `ProcessingEnvironment` (the two sides ran on different hosts).
  - Metrics + v4r 17.5 GB vs 26.3 GB.
- **Evidence:** development runs `EXP_metrics_compress_proof_20261106` (setting tested first, speed test in `speed/speedtest.txt`) and
  `EXP_metrics_compress_proof2_20261106` (`out/compare.txt`, `out/VERDICT.txt`).

---

## v1.8.0 (tag `v1.8.0` on `d51bbeb`, 2026-11-05): Collection 7 MOD44C inputs, all three models refitted

**Input change + model change, all three models** (code = `115b4fc`; models fitted with the recipe below). Version named by the
project lead 2026-10-28 (decision 84); the B refit kept for all three models 2026-10-29 (decision 85). **v1.8.0 requires the
Collection 7 inputs:** set `VCF_MOD44_COLLECTION=7` and point `VCF_MOD44_DIR` at the C7 `.h5` composites (`docs/RUNNING.md`). The
code default stays Collection 6.1 (`61`), which reproduces v1.7.1 exactly; models fitted on one collection must not be used with
the other (the v1.7.0 models on C7 inputs score worse: held-out MAE +0.20 tree, +0.21 bare).

- **Recipe:** the v1.7.0 recipe unchanged (labels 7.0.1, the 2019 key manifests, RF 60 trees, sqrt, leaf 1, seed 0, median), fitted
  on metrics from the C7 inputs; tree, blend partner and bare all refitted, h16v02 ice rows re-sampled through the key manifest.
- **Effects, 2019 (global, 318 tiles + h18v14 without MOD44W, against v1.7.0 on C6.1 inputs):** held-out scores tie (tree +0.009,
  bare +0.011 MAE); global tree and bare means +0.09; N Eurasia tree moves toward the references; the C7 inputs differ from C6.1 by
  a near-uniform calibration shift (about -0.5 % per band, band 5 about -2 %). Known effect: the bare refit adds 1-4 points of bare in
  a few areas no label covers (S Patagonia h13v14 / h14v14 +2-4, dry S Asia, Arctic Canada); in S Patagonia about half of the rise is
  the C7 input effect and half the seed-0 draw of the refit (a second seed gives h13v14 +1.8 instead of +3.65).
- **Bounding coordinates** of the `.h5` product for C7 inputs come from the C7 MOD44CQ root attributes `geospatial_lat_max` /
  `_lat_min` / `_lon_max` / `_lon_min` (equal to the C6.1 `BOUNDINGRECTANGLE` within 5e-13 on 292 tiles); the MODLAND tile table is
  only the fallback.
- **Second year:** the C7 global 2010 run (own-year refit) checks the recipe in another year.

Evidence: `Reports/C7_MOD44C_Inputs_Plan.md`, `Reports/C7_MOD44C_Inputs_Results.md`, `Reports/Version_v1.8.0_Build_Results.md`,
`Reports/V180_Change_Tiles_Reference_Check_Results.md`, `Reports/Bare_Patagonia_Evidence_Synthesis.md`.

Changes in v1.8.0:

- **Product files named with collection 071** (`d51bbeb`, 2026-11-05). The `.h5` product file name and
  `GranuleID` now carry `071` (`MOD44B.A<yyyy>065.<tile>.071.<yyyydddhhmmss>.h5`) instead of `007`, so this code's files cannot be
  confused with the MODAPS Collection 7 MOD44B made with the C code. New setting `VCF_OUTPUT_COLLECTION` (three digits, default
  `071`; e.g. `007` for an operational MODAPS run). `VersionID` (7), `identifier_product_doi` (`10.5067/MODIS/MOD44B.007`) and
  `PGEVersion` are unchanged. `Mod44bH5.find()` falls back to `007` files, so folders written before this change still read.
  **Name and GranuleID only:** with `VCF_OUTPUT_COLLECTION=007` the files are identical to the previous code (148 items compared);
  pixel values unchanged. The 7,632 existing v1.8.0 files (2000-2023) were renamed to match (all PASS). Evidence:
  `H5_071_Naming_And_Bounds_Results.md`.
- **Tile bounds from the C7 input attributes** (`09afc2a`, 2026-11-05). `Mod44bH5.inputGeo()` reads the
  bounds of a C7 `.h5` input from its root attributes `geospatial_lat_max` / `_lat_min` / `_lon_max` / `_lon_min` (new
  `BOUND_ATTRS`); the MODLAND table (`modlandBounds()`) is used only when an input lacks them. The 2026-10-28 finding that C7 inputs
  carry no bounds was wrong. **Metadata only:** the four bound attributes of the `.h5` change in the 5th decimal (largest change
  4.96e-05 degrees, e.g. -40 -> -39.99999999640788); pixel values and every other attribute are unchanged (rule tiles keep the
  table). Proven on two tiles against the previous code, then applied to the 7,632 v1.8.0 files of 2000-2023 (all PASS). Evidence:
  `C7_MOD44C_Inputs_Plan.md` (2026-11-04 correction), `H5_071_Naming_And_Bounds_Results.md`.
- **Collection 7 MOD44C inputs (.h5) as an option** (`115b4fc`, 2026-10-28). New setting
  `VCF_MOD44_COLLECTION` (`61`, the default, or `7`) chooses the MOD44CH / MOD44CQ input collection. With `7` the code reads the
  HDF-EOS5 `.h5` composites from LAADS: `ProductType.fileSuffix` (`.hdf` / `.h5`) is used for the input globs and the InputPointer,
  `ProductTypeMod44` names the C7 datasets, and `BandDayFile` selects HDF5 datasets by name (exactly one match, else an error),
  because their order differs from the HDF4 subdataset index. The `.h5` product's bounding coordinates for C7 inputs come from the
  MODLAND tile table (`model/sn_bound_10deg.txt`, new `Mod44bH5.modlandBounds()`), since the C7 inputs do not carry the HDF4
  metadata that the C6.1 path reads. **C6.1 default: exact** to v1.7.1 on h12v09, h16v02, h17v01, h20v09 (composites, metrics,
  all 7 layers and 126 attributes of the .h5). **C7 inputs: a different input**, h09v05 2019 within 0.1 of v1.7.0 on average per
  layer (tree +0.04, bare -0.11); the full C7 evaluation (drop-in and refit) is plan step T. Evidence:
  `C7_MOD44C_Inputs_Plan.md` (step C) and `C7_MOD44C_F0_C0_Results.md`.
- **Documentation for v1.8.0** (`4f6e2f9`, 2026-10-31): this entry; README, `docs/RUNNING.md`,
  `docs/BUILD.md` and `docs/ALGORITHM.md` name v1.8.0 and its required C7 setting. Docs only.

- **Documentation: six-year evidence and the Iceland tree limitation** (`9abb91d`, 2026-10-26). The v1.7.0
  entry gains the six-year evaluation; `docs/ALGORITHM.md` section 10 gains the Iceland tree overestimate as a known limitation.
  Docs only; no code or value change.
- **README brought up to v1.7.1** (`28b6ea4`, 2026-10-26). Version line v1.7.0 -> v1.7.1, and the intro
  says the product is written as one Collection 7 HDF5 file per tile and year. Docs only; no code or value change.

---

## v1.7.1 (tag `v1.7.1`, 2026-10-26): the Collection 7 product file (HDF5)

**Output format change; product values unchanged** (models = v1.7.0; code `b523484`). Accepted by the project lead 2026-10-26. The map step writes one Collection 7 MOD44B file per tile and
year, `MOD44B.A<yyyy>065.<tile>.007.<yyyydddhhmmss>.h5`, in the HDF-EOS5 layout of the MODAPS C7 granules on LAADS
(`model/Mod44bH5.py`). It is written directly with h5py; MODAPS confirmed the API-Trans step is optional.

- **New default output:** `vcfPredict.py --format h5` (default), `geotiff` or `both`; `runYear` spec `"mapFormat"`. Root attributes
  can be set with `--h5Attr NAME=VALUE` / `"h5Attrs"`. `V4r compose` reads the tree layer from the `.h5` when no GeoTIFF is written,
  and the driver moves a failed map attempt's `.h5` aside like its GeoTIFFs.
- **Corrections against the C-code granules** (`docs/BUILD.md`, section 6):
  - SD `valid_range` 0-5000 instead of 0-275;
  - out-of-projection pixels kept at 250 and declared (`OutOfProjection_Value`), where the C code writes a prediction made on fill
    inputs;
  - run metadata (versions, host, inputs) are this code's own.
- **Environment:** h5py 3.13.0 added (`environment.yml`), on the HDF5 1.14.3 GDAL already brings; no other package changes.
- **Proof** (`EXP_v171_h5_proof_20261026`, 2019, h12v09 / h17v01 / h16v02 / h20v09, map step on the v1.7.0 global inputs):
  - **x86:** v1.7.0 values reproduced (the 7 layers and `chain.json`); the `.h5` fields equal the GeoTIFFs; the structure equals the
    C7 granule apart from `OutOfProjection_Value`; an `.h5`-only run writes no GeoTIFF and gives the same compose statistics.
  - **aarch64 (Grace):** the `.h5` equals the x86 file field by field.
  - The `.h5` is 26-42 % smaller than the 7 GeoTIFFs, with the same map time.
  - Exact.

Evidence: `Reports/V171_HDF5_Product_File_Plan.md`, `Reports/HDF_Product_File_Plan.md` (C7 format addenda).

## v1.7.0 (tag `v1.7.0`, 2026-10-24): desert points in the bare training labels, bare model refitted

**Model change, bare (Percent_NonVegetated) only; no code change** (code = v1.6.0, `b912a74`). Accepted by the project lead 2026-10-24.

- **2,560 bare training points labelled 100** in two hyper-arid desert cores where the model read about 75 % bare (C6 about 89 %):
  2,048 points in two blocks of the Atacama Desert (h11v11, a new bare tile) and 512 points in the Namib Sand Sea (h19v11, every 4th
  of a 2,048-point set; none falls on an existing label). Selected on our own MODIS data. The bare model is refitted with the v1.6.0
  recipe (RF 60 trees, sqrt, leaf 1, seed 0, the 21 bare predictors) on 35 label tiles; tree model and blend partner unchanged.
- **Label set 7.0.1 rebuilt** (not yet delivered, so the set number is kept): `pctbare/VCF_training_pctbare_h11v11.7.0.1.out` (new),
  `pctbare/VCF_training_pctbare_h19v11.7.0.1.out` (replaces the 7.0.0 file; differs only at the 512 points) and the 2019 bare manifest.
  Sampled afresh from the rasters, the rows equal the 2019 manifest's (keys, labels, train/test parts; 13,883,432 rows); only their
  order differs, as for the ice points (`docs/TRAINING_LABELS.md`).
- **Effects, 2019 (global, 318 tiles, against v1.6.0):** Quality and Cloud identical on every tile; the 27 rule tiles identical; tree
  changes only where bare changes (BP10 / sum cap). Mean bare: Atacama 75-77 -> 86-88, Namib 75.6 -> 85.2. Elsewhere the change is
  within refit noise (global mean bare -0.04). Greenland ice unchanged. Held-out bare MAE a tie (-0.0010).
- **Second year, 2010** (own-year refits of all models, 117 tiles): held-out bare a tie against the v1.6.0 recipe refitted on the same
  2010 rows (-0.0008, 95 % CI [-0.004, +0.0025]); Atacama 89-92 and Namib 88 % bare (C6 2010: 86-90); tree + non-tree + bare = 100 on
  all land. Bare is expected to vary between years with rainfall effects on grasses.
- **Six years** (2000, 2004, 2009, 2010, 2014, 2019; own-year refits, 117 tiles per year): held-out bare a tie against the v1.6.0 recipe
  refitted on the same year's rows in every year (-0.0015 to +0.0015 MAE, every 95 % CI across 0); the desert points are learned in
  every year (mean prediction 99.7-100); tree + non-tree + bare = 100 on every land pixel; Greenland ice interior 95-100 % at bare 100.
  Year-to-year, the bare maps move less than C6's (mean |difference| from 2019: 5.0-5.3 against 6.8-7.6).
- The v1.6.0 code was also shown to give the same results on aarch64 (NVIDIA Grace) as on x86 (composites, metrics, maps and fitted
  trees; only the joblib `impurity` field of the model files differs in bytes); the 2019 v1.7.0 maps were made there.

Evidence: `Reports/Desert_Core_Rows_Results.md`, `Reports/Desert_Rows_Variants_Results.md` (arm A2c), `Reports/A2c_Global_2019_Results.md`,
`Reports/A2c_2010_Results.md`, `Reports/A2c_Years_Eval_Results.md`, `Reports/ARM64_Grace_Exactness_Proof_Results.md`, `Reports/V170_Delivery_Plan.md`.

## v1.6.0 (tag `v1.6.0`, 2026-10-22): winter fill for missing inputs, models refitted

- **Missing inputs at polar night** (`model/CompositeDayFile.py`, `fillMissing`; F3, `ed0c13f`, 2026-10-21). A missing MOD44C granule used to enter its 48-day
  period as 10000 at every pixel. In polar night the granules that exist are set to 16000 by the low-sun substitution (LE0), so a
  tile with a missing polar-night granule composited its winter periods lower (e.g. 14000 instead of 16000) than a neighbour without
  the gap. Every v01 tile lacks MOD44CQ days 337 and 353 in 2019, and percent bare showed a step of about 17 points where v01 meets
  v02. Now a missing granule is 16000 wherever every present input of its period is 16000, and 10000 elsewhere, as before; its masks
  stay all bad. **Product change** on tiles with a missing input (composites change only at those pixels); **exact** on tiles with
  all inputs. Tests: `FillMissingTestCase` in `model/tests/test_CompositeDayFile.py`. The models must be refitted with this code
  (the v01 training tiles' predictors change); v1.6.0's models are.
- **Global 2019 build and acceptance** (2026-10-22). All 318 tiles of 2019 mapped with this code and freshly fitted models. The
  bare step at the v01 / v02 boundary went from about −17 to −0.4 points (11 of 12 tile columns within ±5). Held-out labels: tree a
  tie (+0.0014 MAE); bare +0.047 MAE, all of it in the v01 and v02 rows. Greenland ice interior unchanged (100%). Quality and Cloud
  layers identical to v1.5.1 on every tile. Away from the boundary, unlabelled drylands moved by 0.5-2 points of bare (refit
  sensitivity far from the labels; see `docs/ALGORITHM.md`, section 10).
- **Known limitations** written up in `docs/ALGORITHM.md` section 10 (regions far from the labels, low SD is not correctness,
  regional label conventions) (`bf9f597`, 2026-10-22).
- **Clean-environment proof** (2026-10-22). The v1.6.0 code in the conda environment of `docs/BUILD.md` (no container) reproduced the
  global 2019 v1.6.0 run with its fitted models on h12v01 and h12v09: composites byte for byte (V4r composites too), metrics and the 7
  map layers by value. `docs/BUILD.md` section 6.
- This is the version prepared for MODAPS (v1.5.2 was not sent); the hand-over has not happened yet.

## v1.5.2 (tag `v1.5.2`, 2026-10-21): MODAPS delivery clean-up

- **Conda environment and documentation** (`e4f77c4`, 2026-10-20). `environment.yml` (conda-forge only, pinned to the product
  versions; GDAL 3.8.5 for 3.8.4; numba 0.61.0 for the compact forests) and `environment-optional.yml` (xgboost); `docs/BUILD.md`,
  `ALGORITHM.md`, `RUNNING.md`, `TRAINING_LABELS.md` (the label archive set 7.0.1 and the h16v02 row-order note); the v1.5.x predictor
  lists `docs/predictors_tree.txt` (64) and `docs/predictors_bare.txt` (21); README rewritten. **Proof** of the v1.5.2 code in this
  environment (activated; no container, no `core`) against the global 2019 v1.5.1 run on h12v09, h17v01, h16v02, h20v09: composites
  byte for byte, metrics and the 7 map layers by value, V4r inputs, the split rows of those tiles and the three refitted models
  byte-identical; `compose.json` differs in its land / dense statistics only (C1) (`FullRuns/EXP_modaps_cleanenv2_20261020/out/compare.txt` + `compare_addendum.txt`).
- **Unit tests** (`4fa8a85`, 2026-10-20). `model/tests/h08v04-2019-pcttree-training+obsForRF.parq.skip` restored (the sweep
  removed it as unused, but `test_MasterTraining` uses it). `test_VcfPredict_roundingHighLat` brought up to date with v1.4.1-v1.5.1
  (stand-ins for the blend partner, BP10, `chain.json`, Quality / Cloud and the rule-tile guard; assertions unchanged). The 8 test
  files that read no NCCS data pass in the clean conda environment. No code change.
- **Blend A compose statistics without C6** (`8bce306`, 2026-10-20). `V4r.composeStats` read C6 MOD44B for its land and dense
  pixels; they now come from the run's own tree map (land = map <= 100, dense = 60-100). Project lead, C1. `<tile>_compose.json` is
  diagnostic only (nothing reads it back): its land / dense / gate statistics change, **no product value changes**.
- **Tiles with no MOD44W skipped and listed** (`4f2790f`, 2026-10-20). `YearRun` gives such a tile no tasks, writes it to
  `status/skipped_no_mod44w.txt` and logs a warning, instead of a map task that failed twice (h18v14 in 2019). Project lead, Q4 (skip
  and log). **Exact** on every other tile.
- **Input locations in `model/Settings.py`** (`6f42ab4`, 2026-10-20). MOD44C, MOD44W and MOD09A1 folders from `VCF_MOD44_DIR`,
  `VCF_MOD44W_DIR`, `VCF_MOD09A1_DIR`, with the NCCS ADAPT paths as defaults (our runs unchanged); `VcfPredict` re-exports
  `MOD44_DIR` / `MOD44W_DIR`; `view/makeMetrics.py` uses them (its own hard-coded paths removed; `--mod09Dir` defaults to the
  setting). **Exact.**
- **No dependency on ilab `core`** (`69bffd4`, 2026-10-20). `Metrics.readMetric` opened metric GeoTIFFs through `core`'s
  `GeospatialImageFile` (the package's only use of `core`); it now opens them with GDAL, with the same checks (file exists, GDAL opens
  it, valid spatial reference). The project lead chose this over copying the class (MODAPS delivery, plan step 4.2). **Exact.**
- **Comments and help text that named removed files** (`cd33f97`, 2026-10-20). `model/BlendA.py`,
  `model/CompositeDayFile.py`, `model/VcfPredict.py`, `model/YearRun.py`, `view/vcfPredict.py`, `view/fitAltModel.py` and
  `README.md` named `blend/` scripts, `rfFitFromPge61.py`, `vcfPredictQueue.py` or `docs/reports/`; they now name the package step
  (e.g. the cloud counts come from `model/V4r.py` in the metrics task) or say where the old file is (tag `v1.5.1`). `model/V4r.py`'s
  comments follow with its own change. **No value change**: comments, docstrings, `--help` strings and one error message only (the
  code is identical with string constants ignored).
- **Clean sweep: files an operational run does not use removed** (`2345db1`, 2026-10-20). Project lead,
  2026-10-20: v1.5.2 holds only what production runs plus the options kept as testing only (GPU Monte Carlo, MOD09A1 input,
  xgboost), so the MODAPS team sees what they run. Tag `v1.5.1` and the history keep everything. Removed (366 files): `blend/`
  (v1.4.0 standalone chain, replaced by the package steps; its last gap, the acceptance test, is the entry below); rlgill's 2024-25
  training path (`model/BuildTraining.py`, `view/buildTraining.py`, `masterTraining.py`, `trainingStatus.py`, `parquetToCsv.py`;
  replaced by `TrainingManifest`); `view/rfFitFromPge61.py`, `view/vcfPredictQueue.py`, `view/stateDump.py`, `view/stateDump2.py`;
  `model/CEquivalentMetrics.py`, `model/Utils.py`, `model/ProductTypeMod09G.py`, `model/Band.py` and their tests; `projects/`
  (Weka reproduction), `notebooks/`, `view/editLabeledTraining.ipynb`; `data/` (a 2025 copy of label files nothing reads; the
  labels are delivered as a separate tar); `docs/reports/` (snapshot of the internal reports; new docs follow); the ilab
  `requirements/Dockerfile` and Docker Hub CI (MODAPS uses no containers; a conda `environment.yml` follows).
  `model/tests/test_VcfPredict.py` uses 4800 x 4800 directly instead of `Band.ROWS`/`Band.COLS`. **No value change** (no
  production module changed). Check: every kept module imports and every kept command's `--help` runs in the ilab container,
  except the 3 GPU Monte Carlo modules, which need CuPy on a GPU node (unchanged) (`FullRuns/EXP_sweep_import_20261020/out/check.txt`).
  The full exactness proof runs on the finished v1.5.2 tree (`Reports/MODAPS_Delivery_Plan.md`, step 5).
- **Partner split acceptance test moved into the package** (`949f414`, 2026-10-20).
  `TrainingManifest.accept` and `trainingManifest.py accept` replace `blend/accept_split.py`, the one v1.4.0 `blend/` script with no
  package equivalent: the blend A partner's split (V4r root, low-sun off) must have the same keys and labels as the standard split
  of the same manifest, and at rows V4r never replaced, every predictor must equal the standard value. Unlike the old script, the
  value check skips tiles with low-sun substitution (since v1.4.0 the standard split is LE0 there, so values differ by design); it
  reports which tiles it compared. Exit 1 on FAIL. Needed by MODAPS, who refit the partner every year (`Reports/MODAPS_Delivery_Plan.md`,
  section 7.1). **No value change** (a check only; nothing calls it in a run). Evidence: on the global 2019 v1.5.1 splits, old and
  new give the same rows, keys, labels and replaced shares; new PASS (27 tiles value-compared, 0 differing cells); standard = bare
  split gives FAIL, exit 1 (`FullRuns/EXP_accept_proof_20261020/out/compare.txt`).

## v1.5.1 (tag `v1.5.1`, 2026-10-19): memory fixes and the v15-v17 rule tiles

v1.5.0's models with less memory per task, and rows v15-v17 mapped by rule (project lead, 2026-10-19). The models are v1.5.0's
(no refit). Every item is **exact** against v1.5.0 except the v15-v17 tiles, which are new. Memory per task (ngaproc, 2019): split
~10x less, map 18 -> 2.4-3.5 GB, metrics 34.8 -> 30.9 GB on a blend tile (`Reports/Run_Cost_Reference.md`).

- **Rows v15-v17 mapped by rule (Antarctica)** (`2f162db`, 2026-10-19). There is no MOD44C for
  these tiles, so `model/RuleTile.py` marks them and `VcfPredict.forRuleTiles` writes their 7 layers from MOD44W alone, with no
  metrics and no models: land tree cover 0, non-vegetated 100, non-tree vegetation 0, both SD layers 0, Quality and Cloud with all 8
  period bits set (255; as on a v00 tile's periods without input); water 200 and out-of-projection 250 in the cover layers, 0 in the
  others. `YearRun` gives a rule tile only its map task (no metrics task, no model dependencies); `view/vcfPredict.py` needs the
  model files only for other tiles. MOD44W has 27 tiles in these rows (h14v15 and h17v15 are all water). Project lead, 2026-10-19
  (to-do 26, global plan G14). **Product change for rows v15-v17 only** (new tiles; never mapped before; C6 has none). **Exact** on
  every other tile: 7 layers on h12v09, h17v01, h16v02, h20v09 equal the previous code's, and the run driver's tasks, dependencies
  and commands are identical. Evidence: `Reports/V15_V17_Rule_Tiles_Results.md` (`FullRuns/EXP_ruletiles_20261019`).
- **The metrics task frees its main-phase data before the V4r build** (`607d667`, 2026-10-19).
  `YearRun.warmMetrics` deletes the low-sun (LE0) phase's `Metrics` object and collects it before the V4r composites are built on
  blend tiles; before, it stayed alive (about 7 GB) through the V4r phase. **Exact:** h12v09's metrics root (composites byte for
  byte, metrics by value), V4r root and counts equal those of the previous code. Peak of the task 34.8 -> 30.9 GB (main process at
  the V4r start 7.0 -> 3.4 GB; V4r metrics phase 23.8 -> 17.3 GB), 751 -> 705 s. Evidence: `Reports/Metrics_Memory_M1_Results.md`.
- **Maps predicted a block of lines at a time** (`13c14fd`, 2026-10-19). `VcfPredict` predicts the ensemble
  members on about 1 M pixels (208 lines) at a time, each block's float32 predictor rows read straight from the metric files
  (`Metrics.iterTableFromRf`: every file opened once, read a block of lines at a time), as the C code predicts pixel by pixel; no
  whole-tile predictor table is held. `getTableFromRf` and the split reader share the same block reading (`_openBands`, `_readBlock`).
  **Exact:** 7 map layers on h12v09, h17v01, h16v02, h20v09 equal v1.5.0's, also with two map tasks at once; splits unchanged. Map task
  peak (with memory-mapped models) 7.3-8.6 -> 2.4-3.5 GB (from 18.0-18.6 GB at v1.5.0), same time; two tasks on one node 4.7 GB.
  Evidence: `Reports/Map_Block_Prediction_Proof_Results.md`.
- **Compact models memory-mapped by default** (`f91a599`, 2026-10-19). `VcfPredict._loadModel` maps a
  compact model's arrays unless `VCF_COMPACT_MMAP=0` (before: only with `VCF_COMPACT_MMAP=1`). Map tasks on one node share the model
  pages through the file cache, and the pages are not private memory. Identical predictions (v1.4.1 S10; again 2026-10-19: 7 layers on
  4 tiles). About 3 GB less private memory per map task. Evidence: `Reports/Map_Memory_Proof_Results.md`, `Reports/Map_Block_Prediction_Proof_Results.md`.
- **Map inputs read from the metric files in blocks** (`d963313`, 2026-10-19). `Metrics.getTableFromRf`
  builds a map's full-tile float32 predictor table (one row per pixel, one column per distinct predictor) a block of 256 lines at a
  time, straight from the metric files, without holding whole files or a second copy; `VcfPredict` uses it for the ensemble-member
  prediction (production: median + SD layers). Before, every band of every metric file was cached, then copied into a DataFrame and
  again into a float32 array. The block reading is shared with `getRowsFromRf` (`_rfByFile`, `_readBlocks`). **Exact:** the 7 map
  layers equal v1.5.0's on h12v09, h17v01, h16v02, h20v09 (blend on h12v09, h20v09); the tree and bare splits are unchanged. Map task
  peak 18.0-18.6 -> 9.6-10.4 GB. With `VCF_COMPACT_MMAP=1` (memory-mapped compact models, already available): 7.3-8.6 GB, and two map
  tasks on one node 14.4 GB instead of 21 GB. Evidence: `Reports/Map_Memory_Proof_Results.md`.
- **A stopped run ends every process of its tasks** (`3414283`, 2026-10-19). `YearRun` starts each task in
  its own session (process group) and, on STOP, sends the group SIGTERM, then SIGKILL to whatever is left after 30 s; before, only
  the task's first process got SIGTERM, and a split's pool workers were left running (once 215 GB of orphans held a node).
  `TrainingManifest.build` terminates its pool workers on any exception, and `view/trainingManifest.py` turns SIGTERM into a normal
  exit so that path runs. Values unchanged (in the same proof). Stop test: STOP during a 6-worker tree split; 60 s later no process
  of the split's group and none under the run root was left (the group needed the SIGKILL after the 30 s grace). Evidence:
  `Reports/Split_Memory_Fix_Proof_Results.md`.
- **Training rows read from the metric files in blocks, not whole files** (`ae17543`, 2026-10-19).
  `Metrics.getRowsFromRf` returns the predictor values at given pixels without holding whole metric files: each file is read once
  with GDAL in blocks of 256 lines, only the bands the predictors need and only lines holding a training pixel, and GDAL's block
  cache is flushed after each block (the files are pixel-interleaved, so one read gives every band of every pixel in it).
  `TrainingManifest._tileFeatures` uses it instead of `getMetricFromRf` per predictor, which loaded every band of every file (e.g. all
  72 of UnsortedMonthlyBands for 24 used) into the read cache and, with a finished tile not freed until garbage collection, made each
  split worker hold 2-3 tiles at once (108-140 GB per 6-worker split). The name parsing of `getMetricFromRf` moved into `_rfParts` and
  `_bandName`, which both use; prediction still reads through `getMetricFromRf`. **Exact:** splits (tree, bare, partner), models,
  metrics and the 7 map layers equal v1.5.0's on 4 map tiles + 15 metrics tiles. Split alone, 13 tiles, 6 workers: tree 38.3 -> 3.6 GB
  peak and 204 -> 29 s; bare 46.3 -> 4.8 GB and 104 -> 21 s. Evidence: `Reports/Split_Memory_Fix_Proof_Results.md`
  (`Reports/Split_Memory_Step1_Results.md` for the cause).

## v1.5.0 (tag `v1.5.0`, 2026-10-19): new bare training set, no code change

**Model change, bare (Percent_NonVegetated) only.** The code is v1.4.1 (`f401421`) unchanged. The bare model is refitted (RF 60
trees, sqrt, leaf 1, seed 0, the 21 v1.4.1 bare predictors) on 33 label tiles instead of 20:
- v1.4.1's 20 tiles;
- plus 13 legacy bare label tiles (h08v06 h09v06 h13v02 h17v07 h18v08 h20v07 h21v07 h21v09 h26v03 h26v04 h27v03 h30v11 h31v09),
  with h10v02 and h21v08 left out;
- plus the 10,000 h16v02 ice points, re-sampled from that year's metrics.

The manifest is drawn with the fresh-sample mode (P4). The tree model and the blend partner are v1.4.1's, unchanged.

Effects (2019, 69 product tiles, against v1.4.1):
- Quality, Cloud and tree SD are identical. Tree cover changes only through the bare-dependent rules (BP10: 19,960 px; blend raw-bare
  cap), with 0 other tree differences.
- Bare: mean −0.91 (tile range −14.4 to +1.6). The lowering is on the pattern-A tiles (South America, central and southern Africa,
  Australia), which all move closer to ESA WorldCover.
- Held-out bare MAE (old 21-tile set): 3.8022 vs 3.7942 (+0.008; tile bootstrap 95% CI [0.000, +0.017]), accepted as a tie by the
  project lead.
- Ice tiles are unchanged within limits.

Run: `FullRuns/v150_20261018` (84 maps). The models are not in the package. Evidence: `Reports/Version_v1.5.0_Build_Results.md`,
plan `Reports/Version_v1.5.0_Build_Plan.md`, candidate `Reports/T2c_Drop_h10v02_Results.md`.

## v1.4.1 (tag on `f401421`, 2026-10-18): code tidy-up and production benchmark

Goal: the v1.4.0 product from one package, in one driver per year, with exact speed-ups, then a benchmark against the C code (time,
memory, disk). Every item below is **exact** against v1.4.0 unless stated (S7 changes the 2019 blend layers; see its entry). Tagged 2026-10-18 after the parity run (benchmark arm F PASS with the h19v12 exception, `Reports/V141_Production_Benchmark_Results.md`).
Plan: `Reports/V141_Code_Tidyup_And_Full_Retrain_Plan.md`.

- **Fresh-sample mode: the training sample drawn from the label rasters** (P4, `f401421`, 2026-10-17).
  `TrainingManifest.sample` / `trainingManifest.py sample` writes a manifest straight from the label files, using the rule the
  product's splits were made with. Every labelled pixel (value != 255) of each tile is a row, sorted by key (tid-year, x = row,
  y = column). A row is held out when the pandas hash of its key is 0 mod 5. Extra label rows (`--extra`: the 10,000 h16v02 ice
  points, label 100, a fixed label input whose predictors each run recomputes) are appended per part. Row ids are `range` (bare) or
  `position` (tree), as in the v1.4.0 splits. Exact: from the v5.0.3samp tree labels (63 tiles), the 20 legacy bare label files and
  the ice points, both manifests equal v1.4.0's (values, dtypes, order; 11,440,984 tree and 10,799,061 bare rows), and keys-only
  splits are byte-identical. About 25 s per manifest. A year can now be built with no input from an earlier version (benchmark arm F). Evidence: `Reports/V141_P4_Fresh_Sample_Results.md`.
- **V4r inputs and the blend partner built in the year driver** (S7, `548498e`, 2026-10-17). `model/V4r.py` makes the blend A
  partner inputs (V4r composites, snow-aware cloud counts, compose statistics) per tile from the HDF inputs in low-sun mode off,
  without daily files; the arithmetic is `blend/v4r_year.py`'s. `YearRun` builds them in `metrics:<tile>` for the partner's blend
  tiles and training tiles, and the partner is either fitted in the run (`split:partner` from the V4r root + `fit:partner`; the
  default, since a partner is year-specific), given as a fixed model, or borrowed as before (ready-made V4r metrics and counts).
  About 1.5-2.3 min per tile against about 10 for the v1.4.0 path. **Product change for 2019 blend tiles only:** the V4r composites
  and counts equal v1.4.0's (0 differences on 4 tiles; h12v09 composites byte-identical; counts equal on 61 of 63 tiles), but a
  partner refitted from current inputs cannot equal V4R60. V4R60's training rows on h16v01 predate the Greenland zenith fix
  (`13773db`), and on h24v04 / h27v06 its old build read the 2020065 slot that the pipeline never reads. Held-out: refit vs V4R60
  +0.004 MAE (95% tile bootstrap [-0.002, +0.012]; +0.001 on the 60 tiles with identical inputs): a tie, accepted by the project lead.
  On the 4 test maps, tree cover changes on 3.50 M px of h12v09 and 0.10 M px of h20v09 (non-vegetated: 2 and 283 px); h16v02,
  h17v01 and the SD, Quality and Cloud layers are identical. Tree and bare splits and models remain exact.
  Evidence: `Reports/V141_S7_Proof_Partner_Diagnosis_Results.md`, plan `Reports/V141_S6_S7_S8_Plan.md`.
- **Dailies kept in memory** (S6, `50785f2`, 2026-10-17). `BandDayFile` no longer writes the daily inputs to
  `1-Days` (each is read once, by the worker that builds its composite); composites and metrics are written as before, and existing
  daily files are still read. `makeMetrics.py --writeIntermediates` and the year driver's `writeDailiesTiles` write them for
  diagnostics (`VCF_WRITE_DAILIES=1`, seen by the spawned workers); `blend/days_year.py` always writes them (the v1.4.0 V4r path).
  8.48 GB less written per tile (~2.5 TB per 292-tile year); run time unchanged. Exact: composites, metrics and all 7 map layers
  identical to `532f9eb` on 4 tiles; written dailies byte-identical; a resumed root rebuilds identical composites without dailies; an
  unstamped root without dailies is still refused. Evidence: `Reports/V141_S6_Dailies_In_Memory_Results.md`.
- **Per-tile clean-up of intermediates in the year driver** (S8, `532f9eb`, 2026-10-17). `YearRun` deletes a tile's `1-Days`,
  `2-Composites` and `3-Metrics` once every task that reads them is done (its map, and the splits of the manifests it is in); a tile
  whose map failed is kept; only real folders inside the run's metrics root are deleted (links and outside paths refused); stamps and
  low-sun counts stay; each deletion logged with exact bytes (`status/cleanup.log`). Spec `cleanup {mode: after_map | off, keepTiles}`
  (default after_map) and `maxBacklog` (holds map-only metrics while that many tiles wait for their map); training tiles' metrics run
  first; `runYear.py run --keepIntermediates` keeps everything. Needed for the global run (a 292-tile year writes ~8-9 TB of
  intermediates without it). Values unchanged: bare split and refit equal v1.4.0's, 4 maps (28 layers) identical; 22 tiles freed
  430.9 GB, exactly their size. Evidence: `Reports/V141_S8_Cleanup_Results.md`.
- **One driver per year** (P5, `f24f68a`, 2026-10-17). `model/YearRun.py` + `view/runYear.py`: metrics -> splits -> fits (+ compact
  copy) -> maps as a task graph shared by the nodes through a status folder (claims, slots, memory floors, fit hosts, retry of maps,
  STOP markers), with per-task timing (wall, CPU, peak RSS, bytes) in `timing/tasks.csv`. A 2019 year built from scratch reproduced
  v1.4.0's splits, models (every stored test row) and maps (4 tiles, 28 layers). Evidence: `Reports/V141_S5_P5_Results.md`.
- **Training rows built per tile in parallel** (S5, `da96b2a`, 2026-10-17). `TrainingManifest.build(workers=N)`,
  `trainingManifest.py --workers`. Byte-identical to the serial build; tree split of 63 tiles in 824 s (peak 129.5 GB with 6 workers).
- **Training samples as key manifests** (P4, `954045b`, 2026-10-16). `model/TrainingManifest.py`, `view/trainingManifest.py`: a split
  becomes a manifest of pixel keys + labels, and a split is rebuilt from a manifest and a metrics root. Keys, labels and row index equal
  v1.4.0's on every row; predictors equal on every tile with metrics on disk. Fresh-sample mode not yet included.
- **Blend A, raw-bare cap and BP10 inside the map step** (P3 + S3, `79cb19f`, 2026-10-16). `vcfPredict` makes the v1.4.0 product in
  one call (`--partner ... --counts`; BP10 on by default, `--noBp10`); `model/BlendA.py`. The raw non-vegetated value is reused from the
  same prediction (no second bare prediction). The four standalone blend scripts are deprecated (kept one version). Equal to the
  delivered v1.4.0 product on h12v09.
- **Year required everywhere** (P2, `bce3a08`, 2026-10-16). `blend/rawbare.py`, `bp10_apply.py`, `recompute_split_onepass.py`,
  `view/rfFitFromPge61.py` no longer assume 2019.
- **Low-sun substitution (LE0) is the package default** (P1, `d8c3ef9`, 2026-10-16). `model/LowSun.py`: modes `le0` (default),
  `s70`, `off` (= v1.3.0); `--lowSun`, `--lowSunCheck` on the CLIs; the `VCF_LOWSUN_*` variables still work for one version
  (deprecated). Each metrics root gets a stamp (`lowsun.json`) and per-day substitution counts (`lowsun_counts.csv`), and a root built
  in another mode is refused. **Note:** 34 of v1.4.0's 69 tiles were mapped from metrics built without the substitution (found
  2026-10-16, Q6); with P1 every new run applies it. On those tiles, wherever low-sun inputs occur (e.g. h20v09: 653 composite pixels in
  period 2019353), new maps differ from the delivered v1.4.0 maps, by design; h12v09 has no such inputs in 2019 and is unchanged.
- **Quality / Cloud layers read the stored composite masks** (S12, `b0eaf05`, 2026-10-14). No composite rebuild per map; a map no longer
  needs write access to the metrics folder. Fixed Cloud flag stored as `-cloudfb.npy` (old `-cloud.npy` files, which hold the inverted
  flag, are never read).
- **`fitAltModel --minSamplesLeaf`** (`a13d107`, 2026-10-14). Default 1, unchanged. Leaf sizes 5-100 were tested and not adopted
  (values compressed).
- **Compact random-forest models** (S9, `ac6d680`, 2026-10-14). `model/CompactForest.py`: the same trees as flat arrays with a numba
  predictor, 6.4x smaller (29 GB -> 4.6 GB); thresholds stored so every float32 input takes the same branch. Identical predictions per
  tree, MEDIAN and SD; a map 712 s / 81 GB -> 377 s / 22 GB. `VCF_COMPACT_MMAP=1` memory-maps a model.
- **Quality and Cloud layers; Cloud flag fixed** (`986892b`, 2026-10-13). `Quality-<tile>-<year>.tif` (per-period fallback) and
  `Cloud-<tile>-<year>.tif` (fallback with no clear day), period 1 in bit 0. The per-period Cloud flag was inverted and is now the C
  code's definition (equal to the C code's Cloud on every bit of 5 tiles). Cover layers unchanged.

Planned before the benchmark (not committed): per-tile clean-up of intermediates in the driver (S8, in test 2026-10-17), dailies kept
in memory (S6), V4r composites and counts in the composite pass (S7), and the blend partner trained in the year run (decision D4,
2026-10-17). Plan: `Reports/V141_S6_S7_S8_Plan.md`.

## v1.4.0 (tag on `53eb115`, 2026-10-13)

**Product change.** v1.3.0 + low-sun substitution (LE0, refit) + blend A + BP10. Maps: 2019, 69 tiles, 3 cover layers.

- **Low-sun bright substitution, LE0** (`b3a7142`). With `VCF_LOWSUN_T=70 VCF_LOWSUN_LE0=1`, Band_1-7 and Band_31 inputs with solar
  zenith above 70 or at or below 0 become 16000 (the intent of PGE61 `fix_bands.c`); models refitted on these inputs. Fixes the
  Greenland ice interior and the Iceland / h17v01 weak years. With the variables unset the code is v1.3.0.
  `VCF_ZENITH_NDVI=0` switches the zenith-only NDVI rule off. Evidence: `Low_Sun_Bright_Substitution_S70LE0_Results.md`,
  `Bundle_PreDecision_Checks_Results.md`.
- **Blend A, raw-bare cap, BP10 as standalone scripts** (`53eb115`, `blend/`). Tree cover on rows v06-v11 (30N-30S) blended with a
  partner model (V4R60) trained on V4r composites (a cloud-adapted composite), weighted by a cloud count and the clear model's cover;
  the sum cap uses the raw non-vegetated value; BP10 sets tree 0 / non-vegetated 100 where raw non-vegetated is 100 and tree is 1-9.
  Evidence: `BlendA_Full_Product_v130_Results.md`, `BlendA_Other_Years_Results.md`, `Bare_Priority_Cap_Pixel_Count.md`. Moved into the
  package in v1.4.1 (P3).

## v1.3.0 (tag on `7036b6a`, 2026-10-10)

**Product values same as v1.2.0** (speed-ups exact); one fix enables other years.

- **Parallel composites** (`f3deac7`, `7036b6a`). `Metrics.compositeWorkers`, `makeMetrics.py --workers`: a band's composite periods
  built in processes (GDAL serialises HDF4 reads within one process). Metrics 799 s -> 376 s per tile with 8 workers. Exact.
- **Optional MOD09A1 input** (`9e70feb`). MOD09A1 QA rule and cloud mask; `makeMetrics.py --productType`, `--mod09Dir`. Tested on
  h09v05 2019, not adopted as the product input. MOD44C results unchanged.
- **QA and cloud masks built once per day** (`ca764df`). Not once per band: HDF reads per tile 575 -> 253. Exact.
- **Metric GeoTIFFs written once** (`bb2552e`). No per-band `FlushCache`: metric writes 417 s -> 33 s per tile. Pixel values,
  metadata and layout identical (files ~48 KB smaller).
- **Predictor dates mapped to the metrics' year** (`0a5d21a`). `Metrics.getMetricFromRf` did not do what its comment said, so no model
  could run on another year. Identity for 2019. Used for the 2010 and 2014 products.

## v1.2.0 (tag on `45edf62`, 2026-10-07)

**Model change only** (code = v1.1.0). 10,000 non-vegetated training rows labelled 100 on the h16v02 Greenland ice sheet (regular grid
at least 10 km inside the MOD44C ice edge); non-vegetated model refitted with the v1.1.0 recipe. h16v02 interior ice below 100:
8.7% -> 0.007%; held-out labels within seed noise.

## v1.1.0 (tag on `920d06f`, 2026-10-04)

**Product change.** Random forests of 60 trees for both layers, combined with the MEDIAN of the trees (`--tcAgg median --nvAgg
median`); held-out labels better for both layers (`Candidate_60Trees_Median_Results.md`).

- **MODIS sinusoidal grid in the outputs** (`920d06f`). The GeoTIFFs had no geotransform and a WGS84-ellipsoid projection; they now
  carry the MODIS sphere and the tile's geotransform (checked against C6.1 MOD44B granules).
- **uint8 percent layers, uint16 SD layers** (`0298e4e`). As the historical MOD44B (water 200, out of projection 250, no data 253);
  values unchanged.

## v1.0.0 (tag on `16d6474`, 2026-10-02)

**The first product version**: bit-15 QA, random forests (30 trees, sqrt) for tree cover (MEDIAN) and non-vegetated (MEAN), rounded
values, SD layers, Greenland zenith-only NDVI, high-latitude rule on v00 tiles. Definition: `Product_Versions_and_Work_Map.md`.

- **Rounding and v00 rule** (`16d6474`). Values rounded (`floor(v + 0.5)`, as the C code) instead of truncated, which biased both
  layers down by about half a point. On v00 tiles every land pixel is tree 0, non-vegetated 100.
- **Zenith-only NDVI on 6 Greenland tiles** (`13773db`). NDVI set to 0 in composite periods with no day of 0 < solar zenith < 65.
- **Member pass, aggregation and SD layers** (`6684b88`, `f2d9190`, `92c7edc`, `615557d`). Each ensemble member predicted once;
  MEAN / mid20 / MEDIAN per layer (`--tcAgg`, `--nvAgg`); `Percent_Tree_Cover_SD` and `Percent_NonVegetated_SD` as round(100 x SD)
  (`--noSd` to skip). Unit tests; README section on fitting and layers.
- **C code's 21 non-vegetated predictors as the default** (`2778628`). The hand-written list had translated the C code's indices in
  the wrong layout (13 of 18 names were not the C code's predictors).
- **`fitAltModel.py`** (`8f42c83`). Random forest, XGBoost and HGB fits with the same inputs and outputs as `rfFitFromPge61.py`.
- **Predictions clamped to 0-100; layers sum to 100** (`2a37f9e`). Non-vegetated is reduced to absorb any overshoot; water and
  out-of-projection codes carried into non-tree vegetation.
- **CPU models** (`c69c32d`). cuML `RandomForestRegressor` replaced by scikit-learn models (no GPU on the processing nodes); parallel
  prediction in row blocks; `vcfPredictQueue` predicts many tiles with the models loaded once. A design change.
- **Python mirrors of the C code's derived metrics** (`e0e6478`). `CAttributes`, `CMirrorMetrics` reproduce the C code's 252 derived
  attributes exactly; metric files read once per tile.
- **QA and band fixes for C-code parity** (`1c3ac20`). Adjacency is state bit 6; the aerosol test is MOD44C state bit 15 (PGE72's
  overall QC flag; bits 7-8 overlap other fields and rejected 29-50% of good pixels); zenith cutoff 65; Bands 1-7 clamp removed (the C
  code's never fires); Band_31 clamp at 70; `BuildTraining` honours `trainingDir`.

## Documentation snapshots (no code change)

`docs/reports/` snapshots of the development reports: `335ceb2`, `fe56c5f`, `88baf42`, `0959749`, `f99704a`, `3f8097a`, `3ec71c1`,
`3e4f766`, `41556d0`, `6852581` (2026-09-30 to 2026-10-07).

---

## Keeping this file current

Every code commit on the delivery branch adds its entry here **in the same commit**, under "Unreleased" (or the version being built):
what changed, why, whether values change (exact / product change / model change), the commit's evidence report. When a version is
tagged, the "Unreleased" heading becomes the version heading with its tag commit and date.
