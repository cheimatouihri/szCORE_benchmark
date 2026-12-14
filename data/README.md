# Data

Every algorithm reads its datasets from this folder. Nothing here except this file is in git: the datasets are large,
and the licences for TUSZ (aka TUH) and SeizeIT do not allow sharing them. 

Our host lab, the [Embedded Systems Lab](https://www.epfl.ch/labs/esl/), shared all listed datasets with us directly.

| Folder | Dataset | Format | Licence | How to get it |
|---|---|---|---|---|
| `tusz/` | TUH EEG Seizure Corpus, BIDS version | 19 channels, average reference, 256 Hz | TUH data agreement | Register at [TUH](https://isip.piconepress.com/projects/tuh_eeg), then convert with [epilepsy2bids](https://github.com/esl-epfl/epilepsy2bids) |
| `siena/` | Siena Scalp EEG, BIDS version | 19 channels, average reference, 256 Hz | CC BY 4.0 | [Zenodo 10640762](https://zenodo.org/records/10640762) (4.5 GB): unzip, rename the folder to `siena` |
| `chbmit/` | CHB-MIT Scalp EEG, BIDS version | 18 bipolar channels, 256 Hz | ODC-By 1.0 | [Zenodo 10259996](https://zenodo.org/records/10259996) (21.7 GB, 33 GB unzipped): unzip, rename the folder to `chbmit` |
| `seizeit/` | SeizeIT dataset, BIDS version | 19 channels, average reference, 250 Hz | [Custom KU Leuven license](https://www.kuleuven.be/rdm/en/rdr/custom-kuleuven). It is a restrictive licence which requires a data sharing agreement with KU Leuven to access the files. | Obtain from [KU Leuven](https://rdr.kuleuven.be/dataset.xhtml?persistentId=doi:10.48804/P5Q0OJ) or contact ESL |
| `tusz_v2.0.3/` | Original TUH EEG Seizure Corpus v2.0.3 (only for `stiehl2026_bte`) | EDF, TUH's montages, official train/dev/eval splits, `.csv_bi` / `.csv` labels | TUH data agreement | Register at [TUH](https://isip.piconepress.com/projects/tuh_eeg) and download v2.0.3 as is: the folder holds `edf/train`, `edf/dev`, `edf/eval` |
| `dianalund/` | Private dataset from Filadelfia Danish Epilepsy Centre in Dianalund | 19 channels, average reference, 256 Hz | Private | Contact ESL |

The BIDS compatible versions of the datasets, used by SzCORE, share a common layout:

```
<dataset>/sub-01/ses-01/eeg/sub-01_ses-01_task-szMonitoring_run-00_eeg.edf      the recording
<dataset>/sub-01/ses-01/eeg/sub-01_ses-01_task-szMonitoring_run-00_events.tsv   its seizure labels
```
