# Data

Every algorithm reads its datasets from this folder. Nothing here except this file is in git: the datasets are large,
and TUSZ's licence does not allow sharing it.

| Folder | Dataset | Format | Licence | How to get it |
|---|---|---|---|---|
| `tusz/` | TUH EEG Seizure Corpus, SzCORE version | 19 channels, average reference, 256 Hz | TUH data agreement | Register at [TUH](https://isip.piconepress.com/projects/tuh_eeg), then convert with [epilepsy2bids](https://github.com/esl-epfl/epilepsy2bids) |
| `siena/` | Siena Scalp EEG, SzCORE version | 19 channels, average reference, 256 Hz | CC BY 4.0 | [Zenodo 10640762](https://zenodo.org/records/10640762) (4.5 GB): unzip, rename the folder to `siena` |
| `chbmit/` | CHB-MIT Scalp EEG, SzCORE version | 18 bipolar channels, 256 Hz | ODC-By 1.0 | [Zenodo 10259996](https://zenodo.org/records/10259996) (21.7 GB, 33 GB unzipped): unzip, rename the folder to `chbmit` |

The SzCORE versions share one layout (BIDS):

```
<dataset>/sub-01/ses-01/eeg/sub-01_ses-01_task-szMonitoring_run-00_eeg.edf      the recording
<dataset>/sub-01/ses-01/eeg/sub-01_ses-01_task-szMonitoring_run-00_events.tsv   its seizure labels
```
