# How the MODIS VCF product is made (modis_vcf v2.0.2)

This describes what the code computes, in the order it runs, for a reader who knows remote sensing but not this algorithm. File and
function names point to where each step lives. How to run each step is in [RUNNING.md](RUNNING.md); the training labels are in
[TRAINING_LABELS.md](TRAINING_LABELS.md).

## 1. What the product is

For each MODIS land tile and year, seven 4800 x 4800 layers on the MODIS sinusoidal 250 m grid (231.656 m pixels), written as one
Collection 7 HDF5 file, `MOD44B.A<year>065.<tile>.071.<production time>.h5` (layout in [BUILD.md](BUILD.md), section 6; the same
layers can also be written as GeoTIFFs):

| Layer | Type | Values |
|---|---|---|
| `Percent_Tree_Cover` | uint8 | 0-100 % of the pixel covered by tree canopy |
| `Percent_NonVegetated` | uint8 | 0-100 % bare (also called non-vegetated) |
| `Percent_NonTree_Vegetation` | uint8 | 0-100 %, = 100 - tree - bare |
| `Percent_Tree_Cover_SD` | uint16 | spread of the tree model's trees, round(100 x SD) |
| `Percent_NonVegetated_SD` | uint16 | the same for the bare model |
| `Quality` | uint8 | bit n set = composite period n+1 had no good input (it fell back to a mean of all inputs) |
| `Cloud` | uint8 | bit n set = period n+1 fell back and had no clear (cloud-free) day |

With Aqua fill (v2.0.0, section 4a) the file is `MCD44B.A<year>065.<tile>.071.<production time>.h5`, with an eighth layer
`Aqua_Fill` (uint8, bit n set = period n+1 used Aqua on that pixel).

In the three percent layers, water = 200, outside the projection = 250, no data = 253. In the SD, Quality and Cloud layers, water and
outside the projection are 0. GeoTIFF names, when asked for: `<Layer>-<tile>-<year>.tif`, e.g. `Percent_Tree_Cover-h12v09-2019.tif`.

The three percent layers sum to exactly 100 on every land pixel.

## 2. Inputs

| Input | What is used | Where |
|---|---|---|
| **MOD09GA + MOD09GQ + MODTBGA** (Collection 7 `.h5`, daily L2G; v2.0.0, spec `"input": "dailies"`) | first layer only: bands 1-2 (GQ, 250 m), bands 3-7, state, angles (GA, 500 m / 1 km), band 31 (TBGA); with Aqua fill also MYD09GA / MYD09GQ / MYDTBGA | `model/DailiesComposite.py`, `model/Sensor.py` |
| **MOD44CH / MOD44CQ** (Collection 7 `.h5` since v1.8.0; Collection 6.1 `.hdf` up to v1.7.1; PGE72; spec `"input": "mod44c"`) | 16-day composites: reflectance bands 1-7, band 31 (brightness temperature), solar zenith, the `state` QA word | `model/ProductTypeMod44.py` |
| **MOD44W** (Collection 6.1) | land / water / outside-projection mask, the file for day 001 of the year | `model/ProductTypeMod44W.py` |
| Training labels | percent tree and percent bare per pixel on 98 tiles | [TRAINING_LABELS.md](TRAINING_LABELS.md) |

Input folders are set in `model/Settings.py` (environment variables `VCF_MOD44_DIR`, `VCF_MOD44W_DIR`); the input collection by
`VCF_MOD44_COLLECTION` (default `7`; `61` reads the Collection 6.1 inputs of v1.7.1 and earlier).

### The processing year is not a calendar year

"Year 2019" uses the 23 sixteen-day composites from **day 065 of 2019 to day 049 of 2020**: 19 in 2019 and 4 in 2020. A year can only
be run once the next year's first four composites exist.

Sections 3 and 4 describe the MOD44C path. With `"input": "dailies"` the 8 composites are built as in section 4a instead; every
later step (metrics, models, rules) is the same for both paths, except the two MOD44C-only rules named in section 4a.

## 3. Daily inputs and QA (per 16-day composite)

Each 16-day MOD44C granule is one "day file" (`model/BandDayFile.py`). For each band and pixel a value is **good** when all of these
hold (`ProductTypeMod44.createQaMask`):

- state bits 0-1 (cloud) = 0, bit 2 (cloud shadow) = 0, bit 6 (adjacent to cloud) = 0;
- state bit 15 = 1 (PGE72's overall QC flag; in MOD44C state, bits 7-8 are not an aerosol field, so they are not used);
- solar zenith 0 < solz < 65.

A separate **clear-day** mask uses only the cloud bits (0-1 = 0) and solz < 65 (`createCloudMask`). The same masks apply to every
band, band 31 included.

**Low-sun substitution (mode `le0`, `model/LowSun.py`).** Inputs of bands 1-7 and 31 with solar zenith above 70, or at or below 0 (polar
night), are replaced by 16000 before compositing. This is the intent of the operational C code (`fix_bands.c`) and stops dark,
low-sun values from looking like forest at high latitude. Every metrics folder records the mode (`lowsun.json`) and how many pixels
were replaced per day (`lowsun_counts.csv`). A missing granule becomes a day with no good pixels. Its value is 10000 ("substitute"), except where every input of the period that
is present was set to 16000 by the low-sun substitution: there the missing day is 16000 as well (`CompositeDayFile.fillMissing`).
Without this, tiles whose polar-night granules are missing (every v01 tile in 2019 lacks days 337 and 353) got darker winter periods
than their neighbours whose polar-night granules exist, which showed as a step in percent bare at the v01 / v02 boundary.

## 4. Composite periods (8 per year)

The 23 inputs are grouped three at a time into **8 periods of 48 days**, starting on days 065, 113, 161, 209, 257, 305, 353 and 033
of the next year (the last period has two inputs). For each band, pixel and period (`model/CompositeDayFile.py`):

- the composite is the **mean of the good inputs**;
- if no input is good, it is the **mean of all inputs** ("fallback"); the period's Quality bit is set, and its Cloud bit too when no
  input was a clear day.

NDVI is computed from the composites of bands 1 and 2. On six Greenland tiles (h15v02, h16v00, h16v01, h16v02, h17v00, h17v01) NDVI is
set to 0 in any period with no input of 0 < solz < 65 (`Metrics.ZENITH_ONLY_NDVI_TILES`).

## 4a. Composites from C7 dailies (v2.0.0, `"input": "dailies"`)

The same 8 periods of 48 days (section 4), built directly from the 365 daily L2G files of the processing year (DOY 065 to DOY 064 of
the next year), one sensor at a time (`model/DailiesComposite.py`; the Aqua-Terra Experiment's rules "B2"). Only the first layer of
each daily file is used; GQ and GA must be the same overpass.

- **Good day:** present and valid (bands in -100 to 16000, band 31 > 0); cloud state clear, no internal cloud, no cloud shadow, not
  adjacent to cloud; aerosol low or average (climatology accepted only on snow days); **0 < solar zenith < 72**.
- **Composite of good days:** the mean of the first non-empty group, in this order: snow-free with view zenith < 45, snow-free, snow
  with view zenith < 45, snow.
- **Fallback (no good day), least-bad days first:**
  - F1, no cloud, shadow or high aerosol: mean of the 3 best days;
  - F2, no cloud but shadow or high aerosol: mean of the 3 best days;
  - F3, cloudy but NDVI >= 0 and NIR >= 0.15 (the v1.9.0 guard): mean of the 3 days with the lowest red;
  - F4: mean of every present day, with 16000 where solar zenith >= 72 or <= 0;
  - no present day: 16000 on the globe (polar night), 10000 off it.

  "Best" means snow-free first, then the lowest view zenith. A fallback sets the period's Quality bit, and its Cloud bit when no day
  had a clear cloud state under the sun limit.
- **Aqua fill** (`"aquaFill": true`, `model/AquaFill.py`): Terra and Aqua are composited separately. Where Terra has no good day and
  Aqua has one (and a valid band 6), all 8 bands of that pixel-period come from Aqua, with no offset adjustment; elsewhere the
  pixel stays Terra. The product is then MCD44B, with an eighth layer `Aqua_Fill` (one bit per period, set where Aqua was used). If
  there are no Aqua dailies for the year (Aqua starts on 4 July 2002), the run is Terra only (MOD44B) with a warning.
- **Not applied with dailies:** the low-sun substitution of section 3 (the compositor clamps low sun itself), the zenith-only NDVI rule
  on the Greenland tiles, and the cloud-fallback tree blend.
- **Sensors are descriptions** (`model/Sensor.py`), so another sensor (for example VIIRS) can be added without changing these rules.

## 5. Metrics (the predictors)

From the 8 periods of 9 bands (bands 1-7, band 31, NDVI), `model/Metrics.py` and `model/CMirrorMetrics.py` write per tile:

- `UnsortedMonthlyBands`: the 72 period values themselves (named e.g. `UnsortedMonthlyBands-Band_2-Day_2019353`);
- statistics of the periods, computed exactly as the operational C code does (integer arithmetic): means over period groups
  (`CUnsMean13` = mean of periods 1-2, `Mean16` = 1-4, `Mean19` = 1-6, `Mean46` = 3-4, `Mean79` = 5-6) and an amplitude (`Amp15`),
  over the periods in time order (`CUns...`), ordered by NDVI high to low (`CGreen...`, `CGreenMax` = the greenest period), or by band
  31 high to low (`CTherm...`); and each band sorted on its own (`CSortedRank0`-`7`).

The models use 64 of these for tree cover and 21 for bare (`docs/predictors_tree.txt`, `docs/predictors_bare.txt`). Predictor names
carry 2019 dates; for another year the code maps each date to the same period of that year (`Metrics.getMetricFromRf`), so the same
lists serve every year.

## 6. Models

Random Forest regressions (scikit-learn 1.2.0, `view/fitAltModel.py`): 60 trees, `max_features='sqrt'`, minimum leaf 1, seed 0.

- **Tree cover** model: trained on the tree labels (63 tiles), **fitted every year**: the predictors at each training row are read
  from that year's metrics (the labels stay the same).
- **Bare** model, the **pooled bare model** (since v1.9.0): **one model for every year**, delivered with the code. It is trained on
  the bare labels (35 tiles, including 10,000 points labelled 100 on the Greenland ice sheet and 2,560 points labelled 100 in the
  Atacama Desert and the Namib Sand Sea) with predictors from all 24 years 2000-2023: every training row takes its predictors from one
  year, and the years are dealt out evenly within each tile and label bin (0-20, 21-40, 41-60, 61-99, 100), so each year has about
  462,670 of the 11.1 million rows (`model/PooledSplit.py`). The aim is a bare layer that does not change from year to year
  because of one year's spectral quirks, which a model fitted on a single year learns. Earlier versions fitted the
  bare model every year, like the tree model.
  Runs on dailies composites (section 4a) use a second pooled bare model made the same way from dailies composites, years 2000-2025
  (v2.0.2, `pctbare_pooled_dailies_2000-2025`); each model belongs to its input.

Training rows are every labelled pixel; 20% are held out for testing by a hash of the pixel key (`model/TrainingManifest.py`).

Each model is also saved as a **compact forest** (`model/CompactForest.py`: the same trees as flat arrays, about 6x smaller, predicted
with numba). Its predictions are identical to the scikit-learn model's, tree by tree.

**Prediction** (`model/VcfPredict.py`): every tree predicts every pixel; the layer value is the **median of the 60 trees**, rounded
(`floor(v + 0.5)`), clamped to 0-100; the SD layer is the population SD of the 60 trees x 100, rounded.

## 7. Rules applied after prediction (in this order, `model/VcfPredict.py`)

1. **Cloud-fallback tree blend** (tree cover only, tile rows v06-v11 = about 30 N to 30 S; `model/CloudFallbackBlend.py`). Persistent cloud in the tropics makes the
   standard composites fall back to cloudy means. A second tree model, the **cloud-fallback tree model**, is trained on **cloud-fallback composites**
   (`model/CloudFallback.py`): in a period where every input is cloudy and the period fell back, the cloud-fallback composite takes the single input with the lowest red
   reflectance among those that are not shadow and look vegetated (NDVI >= 0, NIR >= 1500), instead of the mean. These composites are built without
   the low-sun substitution. The cloud-fallback tree model has the same predictors and recipe as the tree model and is fitted every year on cloud-fallback metrics
   of the same tree labels. For each pixel, with `clear` the standard tree model's value and `fallback` the cloud-fallback tree
   model's:

   `tree = floor((1 - w) x clear + w x fallback + 0.5)`, with `w = cloud weight x cover weight`,
   cloud weight = CUR_ZS / 8 when CUR_ZS >= 5 of the 8 periods, else 0 (CUR_ZS = periods that used a cloud-fallback pick with a usable sun angle
   and no snow), cover weight = clip((clear - 20) / 30, 0, 1).

   So the blend acts only where at least 5 periods were persistently cloudy and the standard model already sees more than 20% tree.
   The tree SD layer stays the standard model's. The cloud-fallback tree model's training split is checked against the standard split
   (`trainingManifest accept`).
2. **Sum cap.** Bare is lowered (never tree) so that tree + bare <= 100; non-tree vegetation = 100 - tree - bare.
3. **High-latitude rule.** On row v00 (north of about 80 N) every land pixel is tree 0, bare 100 (the C code's rule).
4. **Water and outside projection** from MOD44W: 200 / 250 in the percent layers.
5. **Bare-priority rule** (the last step; `model/BarePriority.py`; called BP10 up to v1.8.0). Where the bare model's raw value
   (before the sum cap) is 100 and the final tree cover is 1-9: tree 0, bare 100, non-tree vegetation 0, on every tile.
   On deserts, ice and bare rock the tree model often leaves a few percent of tree cover; without this rule the sum cap would lower
   the fully confident bare value to make room for it. Tree cover of 10 % or more is never changed, so sparse woodland is kept.
   Water and outside-projection pixels are not touched.

## 8. Tiles without models

- **Rows v15-v17 (Antarctica)** have no MOD44C. They are written from MOD44W alone (`model/RuleTile.py`): land = tree 0, bare 100,
  non-tree vegetation 0, SD 0, every Quality and Cloud bit set on land.
- **A tile with no MOD44W file** for the year cannot be masked: it is skipped and listed in the run's
  `status/skipped_no_mod44w.txt` (in 2019: h18v14).
- **Polar-night input gaps** (rows v00 and v01 lack some winter MOD44C granules every year) are filled as described in RUNNING.md,
  section "Known input gaps"; they are expected and are not processing failures.

## 9. Differences from the operational C code (PGE61)

The C code trains M5P model trees (Weka) and is the source of the historical MOD44B. The Python code keeps its inputs, QA, periods and
derived metrics (the C-mirror metrics are bit-identical), and differs in: Random Forest models with the median of the trees; the SD,
Quality and Cloud layers; low-sun substitution as the C code intended; the cloud-fallback tree blend; the bare-priority rule; one
pooled bare model for all years; the Greenland ice and desert training points; the v15-v17 rule tiles. The development history and evidence are in `CHANGELOG.md`.

## 10. Known limitations

- **Regions far from the training labels.** The bare labels cover 35 tiles and the tree labels 63. Many drylands have no bare label
  within several hundred to a few thousand kilometres (for example Patagonia, the Monte, the Sahel edge, India and Pakistan, north-west
  Mexico, the Kazakh and Mongolian steppes, the Tibetan plateau). There the models extrapolate: the spread between the trees (the SD
  layers) is high, and the values move by a point or two whenever the training changes. In 2019 the v1.6.0 refit raised bare by
  0.5-2 points on 11 such dryland tiles compared with v1.5.1. Since v1.9.0 the bare model is the same in every year, so this applies
  to bare only when the pooled model is rebuilt; tree cover is still fitted every year.
- **A low SD does not mean a correct value.** The SD shows how much the trees disagree. Where the labels themselves follow a different
  convention, the trees agree on it and the SD is low.
- **Label conventions differ by region.** Pure desert is labelled 100 in the Sahara and Arabia but about 40-80 in the southern
  hemisphere deserts (since v1.7.0, desert-core points labelled 100 in the Atacama and the Namib Sand Sea bring those two to about
  85-92 % bare, close to C6); lichen and prostrate-shrub tundra is about half bare in the North American and Greenland labels but low in the
  Siberian ones. The maps follow the labels in each region.
- **Tree cover in Iceland is overestimated.** There are no tree labels in Iceland or on the Greenland coast (h16v01 has only tree = 0
  labels), so tree cover there is extrapolated. On Iceland's ice-free land (h17v02) tree >= 20 % covers 4-12 % of the area depending
  on the year (2019: 6 %), with a mean of 4-9 %; C6 reads more (7-15 %, mean 7-11). The pixels change from year to year: only about 1 %
  is >= 20 in all of 2000-2019. Tree = 0 labels in Iceland were not added: the nearest spectral analogues are boreal forest-tundra
  label sites (h11v02, h21v02, h18v03), whose tree cover such labels would pull down. On the Greenland coast tree >= 20 is 0-1.5 % and
  below C6; the ice sheet is 0.
