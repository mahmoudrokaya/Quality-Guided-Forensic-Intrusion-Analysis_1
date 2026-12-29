# Quality-Guided Fusion of Semantic Network-Flow Views for Forensic Intrusion Analysis_1

Source code and aggregate experimental results associated with the study of the
same title. This repository is designed as a data-free research software archive.

## Research overview

Network intrusion investigation requires reliable, traceable evidence, not only
an attack prediction. The proposed framework represents network-flow records
through six semantic evidence views: volume, temporal, transport, flags and
errors, directional, and general characteristics.

Forensic Evidence Reliability Fusion (FERF) combines global view importance,
selected using validation data, with record-specific integrity,
information-quality, and temporal-reliability indicators. The framework
distinguishes attack probability from investigation confidence and preserves
the provenance of evidence contributions. The evaluation examines performance,
component contributions, degradation robustness, computational cost, and
statistical uncertainty. Cross-dataset evaluation uses a separate shared
representation and learner: it is not a direct transfer of the full FERF
pipeline. The reported evidence does not establish universal superiority over
optimized global weighting.

## Benchmarks

| Benchmark | Role in the study | Official source |
|---|---|---|
| CICIDS2017 | Complete quantitative evaluation | [Canadian Institute for Cybersecurity, UNB](https://www.unb.ca/cic/datasets/ids-2017.html) |
| CSE-CIC-IDS2018 | Complete quantitative evaluation | [Canadian Institute for Cybersecurity, UNB](https://www.unb.ca/cic/datasets/ids-2018.html) |
| UNSW-NB15 | Considered; readiness criteria not satisfied for equivalent final evaluation | [UNSW dataset record](https://doi.org/10.26190/5d7ac5b1e8485) |
| BoT-IoT | Considered; readiness criteria not satisfied for equivalent final evaluation | [UNSW Canberra](https://research.unsw.edu.au/projects/bot-iot-dataset) |

No original data, cleaned data, network records, sampled training examples,
record-level predictions, split-index files, or trained models are included
in the public repository or its intended Zenodo software archive. Aggregate
experimental results may include model- or fold-level metrics, tables,
statistical summaries and figures. Obtain source data from the original
providers and follow [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

## Repository organization

The intended release uses a single `main` branch, with the implementation and
aggregate results in the following directories. During repository assembly,
some listed files and directories may not yet have been uploaded.

```text
.
|-- Code/                                        # Scientific experimental scripts
|-- Results/
|   |-- Experiment_01_Data_Preparation/
|   |-- Experiment_02_Baseline_Models/
|   |-- Experiment_03_Framework_Validation/
|   |-- Experiment_04_Ablation_Study/
|   |-- Experiment_05_Cross_Dataset_Validation/
|   |-- Experiment_06_Computational_Efficiency/
|   |-- Experiment_07_Statistical_Analysis/
|   `-- Experiment_08_Final_Results/
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- .zenodo.json
|-- .gitignore
|-- .gitattributes
|-- requirements.txt
|-- REPRODUCIBILITY.md
|-- DATA_AVAILABILITY.md
|-- RESULTS_INDEX.md
|-- CHANGELOG.md
`-- MANIFEST.sha256
```

See [RESULTS_INDEX.md](RESULTS_INDEX.md) for the mapping between experiment
directories and the final results. Experiment 8 consolidates existing outputs;
it does not perform additional model training or generate new observations.
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for environment preparation,
evaluation rules, version-selection limitations and integrity checks.

## Setup

Create a Python virtual environment and install the dependencies listed in
[requirements.txt](requirements.txt). This dependency list is a reconstructed
starting point rather than a complete historical environment lock.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the appropriate dataset files separately, configure the local data and
output paths, and review the original script variants before running
experiments. Do not execute every version of a script indiscriminately.

## Manuscript and citation

Associated manuscript: **Quality-Guided Fusion of Semantic Network-Flow Views for Forensic Intrusion Analysis**.

Manuscript authors (manuscript order): Ayman Ghaben; Mais Haj Qasem; Dyala
Ibrahim; Ghada Elmarhomy; Ashraf Alyanbaawi; Abdulqader M. Almars; Walid I.
Khedr; Ibrahim Gad; Elsayed Atlam; Mahmoud Rokaya.

Please cite the archived software version and the associated research paper
when using the implementation or reported results. Software citation metadata
are provided in [CITATION.cff](CITATION.cff) and `.zenodo.json`. The software
citation and manuscript authorship need not be identical.

A version-specific Zenodo DOI will be added after the first complete release
has been archived successfully. No DOI is asserted before registration.

## License

The software is provided under the [MIT License](LICENSE). The third-party
datasets remain subject to the original providers' terms. This license does
not grant rights in those datasets or independently owned third-party materials.

## Release and integrity

The intended first public software release is **v1.0.0**. Before publishing,
verify the selected code and result files, confirm the software authorship,
check all paths and links, validate citation metadata, and regenerate
`MANIFEST.sha256` over all tracked release files (excluding the manifest
itself). The initial manifest covers only the accompanying root-file package.
Zenodo should archive the tagged commit containing the documentation, code
and aggregate results together.
