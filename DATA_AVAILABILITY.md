# Data availability

## Original benchmark datasets

This repository does not redistribute original, cleaned, transformed or
sampled datasets, network-flow records, packet captures, row-level labels,
per-record predictions, split-index files, saved models, or raw experiment
logs. Researchers must obtain input datasets directly from their original
providers.

| Benchmark | Original provider | Official access | Evaluation scope |
|---|---|---|---|
| CICIDS2017 | Canadian Institute for Cybersecurity, University of New Brunswick | [Official dataset page](https://www.unb.ca/cic/datasets/ids-2017.html) | Complete quantitative evaluation |
| CSE-CIC-IDS2018 | Communications Security Establishment and Canadian Institute for Cybersecurity | [Official dataset page and AWS access instructions](https://www.unb.ca/cic/datasets/ids-2018.html) | Complete quantitative evaluation |
| UNSW-NB15 | UNSW Canberra | [UNSW dataset record](https://doi.org/10.26190/5d7ac5b1e8485) | Considered; did not meet readiness criteria for equivalent final evaluation |
| BoT-IoT | UNSW Canberra | [Official dataset page](https://research.unsw.edu.au/projects/bot-iot-dataset) | Considered; did not meet readiness criteria for equivalent final evaluation |

The first two benchmarks support the complete reported quantitative
evaluation. UNSW-NB15 and BoT-IoT are listed because they were considered
in the study, not because equivalent final results were obtained for them.

## Acquisition and use

1. Consult the official pages and comply with each provider's access, license
   and citation requirements.
2. Download the exact appropriate source files to a local data location outside
   the public release. A locally ignored Data/ directory may be used if
   preferred and supported by the scripts.
3. Confirm dataset identity, source file selections and checksums against the
   original provider and available experiment records. Do not substitute one
   benchmark's files for another.
4. Configure and review the data-preparation scripts before execution. Keep
   all derived record-level files local.
5. Follow the verification and preparation pipeline described in
   [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

Exact archived source-file identities and the complete historical environment
must be confirmed before claiming bit-for-bit reproduction. The provider pages
may change their access methods over time.

## Aggregate results and supplementary evidence

The public release is intended to include only reviewed aggregate metrics,
statistical summaries, tables, figures, and associated scientific code. See
[RESULTS_INDEX.md](RESULTS_INDEX.md). The data-free release excludes even
small record-level files, not only large files.

Large supporting artifacts were maintained separately in the institutional
supplementary reproducibility archive identified by the authors:
[Taif University supplementary archive](https://taifedusa-my.sharepoint.com/:f:/g/personal/mahmoudrokaya_tu_edu_sa/IgDHi-yD36I6Spl_2xT-Y4RDAanzJi8hVqgqKH-6oBUtsEE?e=N4O6Cu).
Access is governed separately by its owner. Its permissions and contents
should be confirmed before relying on it for reviewer access. It is not
included in the GitHub or Zenodo software snapshot.

## Dataset citations and terms

- CICIDS2017: I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward
  Generating a New Intrusion Detection Dataset and Intrusion Traffic
  Characterization," ICISSP, 2018. See the official dataset page.
- CSE-CIC-IDS2018: Communications Security Establishment and Canadian
  Institute for Cybersecurity, [CSE-CIC-IDS2018 on AWS](https://www.unb.ca/cic/datasets/ids-2018.html).
  Follow the citation guidance on the provider page.
- UNSW-NB15: N. Moustafa and J. Slay, "UNSW-NB15: A comprehensive data set
  for network intrusion detection systems (UNSW-NB15 network data set),"
  MilCIS, 2015. [DOI](https://doi.org/10.1109/MilCIS.2015.7348942).
- BoT-IoT: N. Koroniotis, N. Moustafa, E. Sitnikova and B. Turnbull,
  "Towards the development of realistic botnet dataset in the Internet of
  Things for network forensic analytics: Bot-IoT dataset," Future
  Generation Computer Systems, 100, 779–796, 2019.
  [DOI](https://doi.org/10.1016/j.future.2019.05.041).

The MIT license in this repository applies to the software under its
author's authority. It does not relicense the third-party benchmarks.
