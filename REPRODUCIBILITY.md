# Reproducibility

## Scope of the archived software

The repository is intended to expose the scientific implementation and
reviewed aggregate outputs for the associated manuscript. It deliberately
omits original and processed datasets, per-record outputs, trained models,
split-index files and other sensitive or large intermediate artifacts.

The source data must be obtained independently using the original links in
[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). Exact replay of a historical
run depends on its data versions, ordered predictors, split construction,
configuration, environment, and retained run identity. These conditions must
be verified; the availability of scientific scripts alone does not establish
bit-for-bit reproducibility.

## 1. Environment

Reported workstation: Windows 11 Pro (64-bit), Intel Core i9, 64 GB DDR4 RAM,
and NVIDIA RTX 4090 (24 GB). GPU acceleration was used where supported;
preprocessing, view construction, reliability computation and data
management were performed on the CPU. Lower-resource systems may require
different runtime or memory provisions.

The original environment was not completely recorded. Archived records
identify scikit-learn 1.7.2 and XGBoost serialization version 3.2.0; the latter
does not establish a separately verified installed package version. The
dependency list is reconstructed from the static scientific-source inventory,
not a dependency lock.

From the repository root, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python --version
python -m pip check
python -m pip freeze > environment-local.txt
```

Retain the resolved environment locally with the experiment logs. The
CSE-CIC-IDS2018 download route may require additional provider-specific tools
(e.g., AWS CLI); consult the official provider instructions. Review any
subprocess calls in the acquisition scripts before running them.

## 2. Local paths and input data

The original experimental scripts may contain workstation-specific absolute
paths. Before running them, inspect the configuration, source/output
directories, dataset names and file selections. Set or adapt local paths
without changing the mathematical method or the evaluation design. Record
and commit reviewed portability changes separately; never overwrite the
original experimental evidence.

Dataset storage and generated record-level results must remain outside the
public release. Do not mistake file-size filtering or .gitignore patterns for
a data-content check.

## 3. Experimental stages

The following mapping identifies the original script families from the
audited experimental folder. Some stages have multiple retained versions.
A listing is not a declaration that every variant produced the manuscript
results. Use the execution records and metric outputs to identify the exact
final script/configuration for each stage before running a reproduction.

| Stage | Audited script or family under Code/ | Intended operation |
|---|---|---|
| Preparation | `00_prepare_project.py`, `01_download_datasets.py`, `01_phase1_acquire_datasets.py`, `02_phase2_step1_file_verification.py`, `03_phase2_step2_clean_datasets.py` | Obtain, verify, and prepare source datasets separately |
| Baselines | `04_experiment_01_baseline_models.py` | Conventional classifier evaluation |
| Representation | `05_experiment_02_1_original_features.py`, `06_experiment_02_2_forensic_evidence_representation.py`, `06_experiment_02_2_multiview_evidence*.py` | Original-feature and semantic multi-view evidence analysis |
| FERF | `07_experiment_03_ferf*.py` | Validation and reliability-aware fusion |
| Ablation and degradation | `08_experiment_04_ablation*.py` | Component comparisons and controlled degradation |
| Transfer | `09_experiment_05_cross_dataset_validation.py` | Auxiliary shared-representation cross-dataset evaluation |
| Efficiency | `10_experiment_06_computational_efficiency*.py` | Computational cost and scaling |
| Statistical analysis | `11_experiment_07_statistical_analysis.py` | Repeated cross-validation and statistical comparisons |
| Consolidation | `12_experiment_08_final_results*.py`, `13_collect_final_results.py` | Consolidate completed experimental outputs, without new model training |

The shared implementation includes `ferf_common.py`. Additional audited
acquisition and inspection scripts may support particular data sources or
local workflows. Legacy repository upload automation is not part of the
scientific pipeline. Review duplicates and variant scripts using original
run manifests before removing or renaming them.

## 4. Evaluation constraints

- Independently prepare the four benchmark sources; apply the implemented
  readiness criteria before inclusion in equivalent final evaluation.
- The reported complete quantitative evaluation is restricted to CICIDS2017
  and CSE-CIC-IDS2018.
- Use the reported stratified 70% training / 10% validation / 20% test
  partition and the run-specific random seeds. The manuscript reports fixed
  random seeds; preserve the exact recorded values rather than assuming
  every script used the same seed.
- Fit preprocessing and predictive models on training data. Use validation
  data for parameter, view-weight and operating-threshold decisions; reserve
  held-out test data for final evaluation.
- The reported reliability coefficients are alpha = 0.35, beta = 0.45 and
  gamma = 0.20. Verify that the executed configuration and archived evidence
  match the manuscript.
- Cross-dataset evaluation uses an auxiliary 66-dimensional shared
  representation (six groups, eleven descriptors per group), with a source
  validation threshold and no adaptation to the target test set; it is not
  a complete FERF transfer.
- Statistical evaluation uses 10 repetitions of five stratified folds (50
  paired evaluations), paired tests, Holm correction, bootstrap confidence
  intervals and Cohen's d as described in the manuscript.
- Do not claim verified row-level matching for separate runs when the
  underlying source-row identities cannot be established.

## 5. Comparing output

The final consolidated report and tables under
`Results/Experiment_08_Final_Results/` are the primary reporting map. See
[RESULTS_INDEX.md](RESULTS_INDEX.md). Check metric definitions, denominators,
configuration labels, dataset names and evaluation stage as well as numeric
agreement. Stochastic or hardware-dependent measurements may vary. Keep
record-level predictions, models and intermediate outputs local.

## 6. Integrity verification and release manifest

The supplied initial MANIFEST.sha256 checks the 11 other root files in this
documentation package. It does not certify implementation or results that
were not yet packaged. After adding the reviewed Code/ and Results/ files,
regenerate the manifest for the entire final tracked release.

To verify the manifest from an extracted directory or local clone:

```powershell
@'
from pathlib import Path
import hashlib
for line in Path("MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ", 1)
    actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit("Mismatch: " + name)
print("All listed SHA-256 checksums match.")
'@ | python -
```

For an existing local Git repository, stage only reviewed files first
(`git add` with explicit paths is preferable to a blind `git add .`).
From its root, run the following to compute hashes from the staged Git
objects (the bytes that will be committed), excluding the manifest itself:

```powershell
@'
import hashlib, subprocess
from pathlib import Path
raw = subprocess.check_output(["git", "ls-files", "-z"])
names = sorted({p.decode("utf-8") for p in raw.split(b"\x00") if p})
lines = []
for name in names:
    if name == "MANIFEST.sha256":
        continue
    blob = subprocess.check_output(["git", "show", ":" + name])
    lines.append(f"{hashlib.sha256(blob).hexdigest()}  {name}")
Path("MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(f"Manifest covers {len(lines)} staged/tracked files.")
'@ | python -
git add MANIFEST.sha256
git diff --cached --stat
```

Confirm there are no unintended files in the Git index, including hidden
metadata, source data or unreviewed record-level outputs. Commit the finished
snapshot only after reviewing the staged paths. Rebuild the manifest when any
covered file changes, and verify the downloaded tagged archive after release.

## 7. Archival release procedure

1. Confirm the exact software author list and license.
2. Confirm the intended repository URL in CITATION.cff and the version in
   both metadata files.
3. Verify final Code/ and Results/ contents and review the manifest.
4. Validate CITATION.cff using [cffconvert](https://github.com/citation-file-format/cff-converter-python)
   and validate the JSON metadata. Zenodo prioritizes .zenodo.json if both
   metadata files are supplied.
5. Enable the new repository in the Zenodo GitHub integration.
6. Publish the GitHub release v1.0.0 targeting the verified main commit.
7. Confirm that Zenodo has archived the intended snapshot and issued its
   version-specific DOI. Inspect the archived file list and metadata.
8. Update the manuscript with the verified repository link and version DOI.
   If citation metadata or documentation changes in a later commit, it does
   not change the already archived version; publish a new version when
   appropriate.

Official documentation:
[Zenodo JSON metadata](https://help.zenodo.org/docs/vcs/describe-software/zenodo-json/),
[Zenodo citation file](https://help.zenodo.org/docs/vcs/describe-software/citation-file/),
[GitHub source code archives](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives).
