# Quality-Guided Fusion of Semantic Network-Flow Views for Forensic Intrusion Analysis

Replication supplement. The package holds the code, the fitted settings and the aggregate results behind the article. The unit of analysis is one network flow.

The article uses two protocols, and each has its own part of this package.

* **Stratified protocol** (Sections 5.1 to 5.3, Tables 3 to 7, Figures 2 and 3): folder `stratified`. It is self-contained and has its own README and result guide.
* **Second protocol**, with later capture days and UNSW-NB15 (Sections 5.4 and 5.5, Tables 8 to 10, Figure 4): folders `reference` (aggregate results), `code` and `cic17` (code). The remaining sections of this file describe it.

`paper/tables.py` rebuilds the values of Tables 3 to 10 and `paper/figures.py` draws Figures 2 to 4 from the aggregate files. `paper/confidence.py` evaluates the investigation confidence of Eq. (7), and `paper/confidence.csv` holds its output.

## Check the reported numbers

Extract the archive into a fresh folder. The first command checks the second protocol and all file digests and needs only Python 3.12. The others need the packages in code/requirements.txt.

    python -B run.py verify
    python -B stratified/code/verify_all.py
    python -B paper/tables.py

The verifier checks file digests, derives rates and balanced accuracy from the confusion counts, checks the two range and margin tests against the number of changed alerts, reconciles family totals, reproduces means of paired trials and the corrected standard errors, and checks the five port contrasts. It reconstructs Table 8, the fits in Figure 4, the paired timing contrasts and the refit cost totals from individual runs. This check does not train a classifier. SHA-256 identifies the supplied bytes and does not certify the origin of third-party datasets.

## Reconstruct the experiment

We used Windows x64, Python 3.12.1 and the versions in code/requirements.txt. Use an empty working copy outside cloud synchronization. Allow more than 7 GB of downloads and at least 20 GB of free working storage, plus the environment. A complete run fits hundreds of classifiers and can take hours on a CPU. The scripts use paths relative to the extracted folder. The following PowerShell example keeps the environment separate.

    $envPath = Join-Path $env:SystemDrive 'dev\envs\tiis-reliability'
    python -m venv $envPath
    $python = Join-Path $envPath 'Scripts\python.exe'
    & $python -m pip install -r code\requirements.txt
    & $python -B run.py all

The same workflow can run in stages. The first stage retrieves the two CIC collections. The UNSW files are fetched automatically when first used by the fitting stage.

    & $python -B run.py download
    & $python -B run.py prepare
    & $python -B run.py fit
    & $python -B run.py analysis
    & $python -B run.py cv baselines controls
    & $python -B run.py timing figures check

The scripts write new aggregates to code/science/results and retain downloaded inputs and models locally. They do not write data to reference. The initial CIC17 cleaning step refuses to overwrite existing cleaned parts. Some later steps reuse completed intermediates, so use a fresh extraction when changing code or inputs. Run check on a complete reproduction with the versions supplied. Numerical differences between platforms or software builds can change near-tied decisions. The checks use the study's expected counts to surface such changes.

## Source files and attribution

* CICIDS2017 comes from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html). See I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, [ICISSP 2018](https://doi.org/10.5220/0006639801080116). The eight machine-learning files used here are available from the [c01dsnap mirror](https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/tree/main). The URLs, file sizes and digests are in cic17/source_inputs.json. The reconstruction uses the part counts in cic17/recorded.json, including the historical million-row allocation. The additional 500,000 observations use source rows outside that million.
* CSE-CIC-IDS2018 was created by the Communications Security Establishment and the Canadian Institute for Cybersecurity. See the [dataset description](https://www.unb.ca/cic/datasets/ids-2018.html) and [AWS Registry](https://registry.opendata.aws/cse-cic-ids2018/). The ten processed files and digests are in code/expected_sources18.json. The cleaning run checks all 88 block sizes. The date match used for reliability is recomputed with explicit day-first parsing in feature_sets.py. The older diagnostic timing field in the recovered CSV is ignored.
* UNSW-NB15 is described by N. Moustafa and J. Slay, [MilCIS 2015](https://doi.org/10.1109/MilCIS.2015.7348942). We used the [distributed numeric and nominal CSV files](https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/tree/6f5f54594dfc80c84264aec4c7cc3d9b162f1e2f) at that pinned commit. SHA-256 values and assertions for the two file sizes in rows are in feature_sets.py.
* The [original project record](https://doi.org/10.5281/zenodo.25765478) documents Forensic Evidence Reliability Fusion (FERF). This package uses ten functions from the [cleaning script](https://github.com/mahmoudrokaya/Quality-Guided-Forensic-Intrusion-Analysis_1/blob/43b86c40efb227aaaff1f119781c58058a5c7c4ebbc3423a297628739cdf96b1/03_phase2_step2_clean_datasets.py) and the proportional allocation function from the [sampling script](https://github.com/mahmoudrokaya/Quality-Guided-Forensic-Intrusion-Analysis_1/blob/43b86c40efb227aaaff1f119781c58058a5c7c4ebbc3423a297628739cdf96b1/06_experiment_02_2_multiview_evidence_v2.py). The applicable copyright and license notices accompany the extracted functions. The reference data in this package are from the experiments in this paper.

For an offline reconstruction using previously obtained files, place the eight verified CSVs in cic17/raw and the ten processed CSVs in code/original18. Place the two named UNSW input files as code/science/training.csv and code/science/testing.csv. Start at prepare. Original traffic, row maps and trained classifiers are excluded from this archive. They can be regenerated locally.

## Finding the evidence

Files in reference use 17, 18 and U for CICIDS2017, CSE-CIC-IDS2018 and UNSW-NB15. Prefix r denotes the auxiliary random partitions. The main key clean uses one representative per training alias and excludes the single-file source port. The copies variant keeps aliases, port adds only source port, and raw retains both. All variants use the primary retained rows for that split.

| Article | Files | What to compare |
| --- | --- | --- |
| Table 3 | stratified/results/baselines18.csv | Rows with mode default |
| Table 4 | stratified/results/clean17.csv, clean18.csv | A0 all, A1 best, A2 equal, A3 global, A4 no_I, A5 no_Q, A6 no_T, A7 FERF |
| Fig. 2 | stratified/results/mask_means17.csv, mask_means18.csv | FERF, global, equal, static (constant penalty) and drop |
| Table 5 | stratified/results/transfer.csv | Source and evaluation identify the direction |
| Tables 6, 7 and Fig. 3 | stratified/results/scores17.csv, scores18.csv, contrasts.csv | Means over 50 folds and corrected paired comparisons |
| Table 8 and Fig. 4 | reference/timing_summary.csv, timing_fits.csv, timing_training.csv | Method H at 50,000 records, fitted lines and training times |
| Table 9 | reference/cutoffs17.csv, cutoffs18.csv, cutoffsU.csv | Rows with operating grid |
| Table 10 | reference/intact*, range*, optimal_cut*, cutoff_moves*, ranking* | Changed decisions, range test, M and the BA differences |
| Section 5.5, seeds | reference/crossed18.csv, crossedU.csv | 25 combinations; own thresholds are fine_a and fine_f |
| Section 5.5, controls | reference/positive_summary*, block_controls* | Correct against shuffled corruption indicator, and timing attributes withheld |
| Section 5.5, confidence | paper/confidence.csv | ROC-AUC of Eq. (7) and of the probability margin |
| Section 4.3, source port | reference/intact_18_port.csv | Test BA with the source port included |

Files in reference that the article does not cite are further sensitivity analyses.

FERF is the code name of heuristic H. Mean freezes H. Learned is L and LearnMean freezes L. The Multi suffix requires positive weights for every view. Unit retains H's selected mixture and cutoff with unit multipliers. Global selects its own constant mixture and cutoff. GateFixed applies L at the settings selected by H. All denotes the full-feature XGBoost classifier. Equal is the unweighted score mean. The scores and quality variants of L in channels* use the score, confidence and disagreement inputs or only the quality and observed fractions. The same rows use the full L mixture and cutoff. Reselect repeats the validation search. The difference to full L in each row uses that row's weights and cutoff.

Rates, balanced accuracy and deltas are proportions in the files. Multiply by 100 for percentage points. In paired comparisons delta is the named adaptive rule minus the alternative, except that the positive control uses the true flag as reference. The changed field always counts both directions. For example, the number of alerts of H that differ from its frozen rule in intact* appears in the Mean row. In dependence* the pooled FERF row gives the same count. Only deterministic counts and paired changes are used for the principal held-out contrasts. Intervals for repeated masks quantify Monte Carlo variation conditional on the flows and fitted rules.

## Model and resampling details

The model scripts are under code/science. Feature_sets defines the column lists, fingerprint screen, measurement blocks and quantile handling. Fit builds the full and fold-specific classifiers. Rules performs the validation searches and fits the error regressions on cross-fitted predictions. Probes, damage, penalties, port_check, validation, channels, envelope, stability and curves implement the interventions and sensitivity checks. Repeat and compare implement the 10 by 5 design. Plots uses only the resulting aggregate tables.

The auxiliary decision tree uses Gini impurity and balanced class weights. The random forest uses 200 trees and balanced weights per bootstrap sample. LightGBM uses 300 iterations, learning rate 0.05, 63 leaves, a column fraction of 0.8 and balanced weights. CatBoost uses 300 iterations of depth eight at learning rate 0.05 and logistic loss. All use seed 42 and the same numeric inputs, imputation and partition assignments. The comparison uses fixed model specifications. Only the operating threshold is chosen on validation. The distinct-score and 1% validation false alarm analyses are included for all four models.

Seeds are set in the scripts. The main weight candidates and tree settings use 42. The two CIC million-row samples use 42 plus the one-based chunk index. The separate CIC17 sample uses 73000 plus that index. Classifier folds use 420 through 422. Shuffles start at 721000, score masks at 91001, validation penalty trials at 673101 and positive controls at 81000. The field deletion sample uses 881 and entry masks start at 23000. The internal subset uses 547 and repetitions start at 3100. Lost scores in learned rules are replaced before computing disagreement. The repeated-fold standard errors are approximate and should not be treated as independent-site uncertainty.


## Timing and memory measurements

After fit and analysis, run the timing stage to measure the models again. It uses the same sampled rows, classifiers, global weights, learned error predictors and cutoffs as the intact comparisons. Data acquisition, raw file parsing, clock flag construction, model loading, reference checks and disk writes fall outside the batch timer. Elapsed time and memory depend on the hardware, process environment and machine load. Verification recomputes summaries and checks decisions within a run without requiring identical milliseconds across machines.

* runtime_study.py generates nested random batches from seed 83101 and restores row order. It randomizes all 74 conditions in each round (seed 76142), discards the warm-up round and reports nine repetitions per condition. All is the single full-feature XGBoost model. H and L run all view predictors with heuristic or learned weights. Direct runs just the selected directional model on CICIDS2017. The study compares every held-out alert and all component scores to the earlier fitted system after stopping the timer.
* The timer starts with numeric fields in memory. It includes selecting columns, filling missing entries from training medians, measuring quality for H and L, evaluating every included tree and applying the decision rule. The final stage covers the reliability calculation, fusion and cutoff for H and L. For a single classifier it covers only thresholding. Feature time includes the work of arranging view outputs. Stage shares are medians of within-run fractions. The rate is batch size divided by median elapsed seconds. The fitted line uses ordinary least squares with a free intercept and one observation per size, the median in milliseconds. Interquartile bars show run variability on this machine.
* runtime_pairs.py randomly orders matched full-batch runs (seed 7526) of plain, screened and frozen inference within each dataset and rule. All compute fresh view scores. The first two also compute quality on every row. The range screen uses a numerical tolerance of 1e-12 and only bypasses weighting and fusion when the alert is determined. The frozen comparator uses the validation means and skips quality processing. The paired time contrast is screened minus plain in each round. The percentage change is the median of the nine differences divided by their respective plain times and multiplied by 100. A negative change indicates a saving. The additional 1,188 decision-stage runs use existing predictions and quality inputs (order seed 10422). These separate diagnostics exclude feature assembly and tree evaluation.
* training_cost.py refits each dataset once in its own process. The full-feature model and the view models use the original split and seed 42. Each fit time includes training matrix assembly and XGBoost fitting. Schema selection, validation search and scoring held-out flows are outside these fit times. The extra cost of L includes the three fresh out-of-fold passes, their fold-specific preparation, predictions and intermediate file access, and the fits of the logistic regressions. Peak memory is the process high-water mark through fitting, including imports, loaded data, the full-feature baseline, views, validation and test scoring, and cross-fitting. The peak is reported in MiB. It is neither incremental memory nor a model-file size. The script checks the regenerated scores, validation choices and decisions against the saved results. It uses temporary storage for the fresh out-of-fold models.

## Paired cutoff and ranking analyses

The controls stage runs after fit and analysis. It needs the original full and three cross-fitted score files, feature configurations and splits, plus the threshold grid from curves.py. To run the primary comparisons alone, execute operating_controls.py audit, cutoff_sweep.py and loss_controls.py in code/science. Running the full controls stage adds four new training seeds for each dataset. The stage refits the full and three fold-specific sets of view models. Tree fits use two threads. The article's Table 8 and Figure 4 profile the primary deployed rules at seed 42. The sensitivity fits and logistic stacker do not enter that timing comparison.

The main prediction setting uses seed 42 for both the classifiers and candidate global mixtures. The model seeds 42 through 46 are crossed with the same five mixture seeds. The three error-prediction folds use 10 times the model seed plus the fold index, starting at zero. Each seed reuses the same partitions and training-derived feature schema, as well as input quality arrays, which are independent of model randomness. The learned multiplier and validation choices are fitted again. The 25 rows per rule and dataset share data. Their ranges describe sensitivity and are not confidence intervals.

In the crossed files, delta is adaptive BA minus frozen BA at the same grid cutoff. For the other comparison subtract fine_f from fine_a. Both fine cutoffs maximize validation BA on each rule's own distinct validation scores and keep the original mixture. Multiply by 100 for percentage points. In ranking files, cap chooses a separate cutoff on benign validation rows for each rule. The test ROC values tpr01 and avg_tpr01 give linearly interpolated recall at 1% FPR and the integral over 0–1% FPR divided by 0.01. These are retrospective discrimination summaries. No test cutoff is transferred to a fitted policy. The stacker is an L2 logistic regression with C = 1 on the standardized out-of-fold score columns. Component files change the training target of the error predictors while holding the primary mixture and cutoff fixed or repeating selection. Geo rows in cutoff_moves replace arithmetic by geometric validation means.

The block_controls files compare intact and loss-matched validation means with each block withheld on test, using saved view models. The matched reference withholds the same block on validation before computing constant multipliers. Each rule retains its primary global weights and cutoff for the shared columns. For the own columns each cutoff is selected separately on validation with the same block withheld. The rows for intact inputs check geometric versus arithmetic means. Flips count disagreements at the shared cutoff. The minimum column allows a new threshold on frozen scores. The ratio divides this count by the number of adaptive alerts when nonzero. The split_tie count sums the minority adaptive label count within each group of equal frozen scores. It is a lower bound due solely to ties.

The disagreement files also report these quantities for intact inputs at the original grid cutoff, the cutoff chosen on benign validation flows and the distinct-score BA cutoff. The ranking files give the empirical FPR and recall just before and after the 1% point. Crossed files provide the interpolated recall and mean up to that point for each setting, using suffixes a and f for adaptive and frozen. These values are stored as proportions.

The minimum count in optimal_cut and sweep compares the adaptive alerts with every prefix of decreasing frozen score ending at a tie boundary, including all and none. The procedure uses no true class labels. It can yield different mismatched flows for different optimal prefixes. The reported count is the minimum cardinality. The script checks this calculation by an independent sweep in reverse order and exhaustively checks all binary alert vectors on four flows for a three-value score alphabet. In the sensitivity columns only the frozen scores are rounded. Cutoff_moves uses the selected adaptive cutoff for the main rows. Fine and Cap rows give the same cutoff to both rules. Quality_counts reports missing input entries per view and mixed-label predictor hashes per partition. The hash counts are repeated for each view, so do not sum them across views.

Run python -B run.py verify to check the packaged aggregates and digests. The verification script reconciles all 150 paired settings, the 3,996 plotted threshold comparisons and the original stage outputs. Recomputing the underlying predictions requires the data and model stages.
