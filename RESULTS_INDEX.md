# Results index

This index maps the eight experiment directories identified in the audited
local experimental repository to their reported purposes and intended
aggregate outputs. File and directory names preserve the audited structure.
Links become available when the corresponding reviewed artifacts are
uploaded. No original input data, cleaned-data partitions, predictions,
trained models or raw logs should be copied into these directories.

| Stage | Directory | Representative aggregate outputs |
|---|---|---|
| 1. Data preparation | [Experiment_01_Data_Preparation](Results/Experiment_01_Data_Preparation/) | Acquisition, verification and cleaning summaries; label distributions |
| 2. Baseline models | [Experiment_02_Baseline_Models](Results/Experiment_02_Baseline_Models/) | Baseline_Model_Results.csv, Baseline_Model_Ranking.csv, Dataset_Readiness.csv, aggregate confusion matrices |
| 3. Framework validation | [Experiment_03_Framework_Validation](Results/Experiment_03_Framework_Validation/) | Original_Feature_Evaluation_Results.csv, Forensic_Evidence_Representation_Results.csv, Original_vs_Evidence_Comparison.csv, FERF_Method_Comparison.csv, FERF_Validation_Results.csv, reliability summaries, aggregate ROC/PR figures |
| 4. Ablation and degradation | [Experiment_04_Ablation_Study](Results/Experiment_04_Ablation_Study/) | Ablation_Results.csv, Ablation_Deltas_vs_Full_FERF.csv, Evidence_Degradation_Summary.csv |
| 5. Cross-dataset validation | [Experiment_05_Cross_Dataset_Validation](Results/Experiment_05_Cross_Dataset_Validation/) | Cross_Dataset_Results.csv, Within_vs_Cross_Dataset.csv, cross-dataset metric matrices |
| 6. Efficiency and scalability | [Experiment_06_Computational_Efficiency](Results/Experiment_06_Computational_Efficiency/) | Computational_Efficiency_Summary.csv, Scalability_Summary.csv, Scalability_Linear_Fit.csv |
| 7. Statistical analysis | [Experiment_07_Statistical_Analysis](Results/Experiment_07_Statistical_Analysis/) | Statistical_Performance_Summary.csv, Paired_Statistical_Tests.csv, Repeated_CV_Scores.csv, Effect_Sizes.csv, Bootstrap_Confidence_Intervals.csv |
| 8. Result consolidation | [Experiment_08_Final_Results](Results/Experiment_08_Final_Results/) | Consolidated results report, final data assessment, final comparison tables and claims-to-evidence matrix |

Stages refer to result-directory organization. Some script filenames use a
different historical experiment numbering sequence; consult
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the stage-to-script mapping.

## Final consolidated results

Experiment 8 consolidates outputs from the earlier experiments. It is not
an additional training stage and does not introduce new experimental
observations. The audited report path is
[Experiment_08_Final_Results_Report.md](Results/Experiment_08_Final_Results/Reports/Experiment_08_Final_Results_Report.md).

The twelve audited consolidated table paths are listed below. Retain only
tables confirmed to contain aggregate results, including fold-level
evaluation scores rather than per-observation predictions.

| File | Purpose |
|---|---|
| [Final_Baseline_Results.csv](Results/Experiment_08_Final_Results/Tables/Final_Baseline_Results.csv) | Conventional baseline results |
| [Final_Claims_Evidence_Matrix.csv](Results/Experiment_08_Final_Results/Tables/Final_Claims_Evidence_Matrix.csv) | Link reported claims to experimental evidence |
| [Final_Clean_Ablation_Comparison.csv](Results/Experiment_08_Final_Results/Tables/Final_Clean_Ablation_Comparison.csv) | Clean-input component comparison |
| [Final_Computational_Efficiency.csv](Results/Experiment_08_Final_Results/Tables/Final_Computational_Efficiency.csv) | Training and inference resource measures |
| [Final_Cross_Dataset_Results.csv](Results/Experiment_08_Final_Results/Tables/Final_Cross_Dataset_Results.csv) | Auxiliary cross-dataset evaluation |
| [Final_Dataset_Assessment.csv](Results/Experiment_08_Final_Results/Tables/Final_Dataset_Assessment.csv) | Dataset readiness and assessment |
| [Final_Descriptive_Statistics.csv](Results/Experiment_08_Final_Results/Tables/Final_Descriptive_Statistics.csv) | Descriptive statistics |
| [Final_Evidence_Degradation_Comparison.csv](Results/Experiment_08_Final_Results/Tables/Final_Evidence_Degradation_Comparison.csv) | Comparative robustness under evidence degradation |
| [Final_Paired_Statistical_Tests.csv](Results/Experiment_08_Final_Results/Tables/Final_Paired_Statistical_Tests.csv) | Paired statistical comparisons |
| [Final_Repeated_CV_Scores.csv](Results/Experiment_08_Final_Results/Tables/Final_Repeated_CV_Scores.csv) | Repeat/fold-level aggregated evaluation scores |
| [Final_Scalability.csv](Results/Experiment_08_Final_Results/Tables/Final_Scalability.csv) | Computational scaling |
| [Final_Statistical_Performance_Summary.csv](Results/Experiment_08_Final_Results/Tables/Final_Statistical_Performance_Summary.csv) | Overall statistical performance summary |

## Interpretation and integrity

The principal complete quantitative evaluation concerns CICIDS2017 and
CSE-CIC-IDS2018. Readiness summaries may also refer to UNSW-NB15 and BoT-IoT;
their presence does not imply an equivalent final evaluation. Interpret
cross-dataset transfer according to its separate auxiliary design.

Use the final consolidated outputs alongside the stage-specific aggregate
reports to verify the paper's stated findings. The release should retain a
manifest covering all included files. Resolve any duplicated or stale result
versions with the original experimental run records before publication.
