from data.data_utils_modified import getSeizureTimes
root = "/Users/AliSawyer/Documents/EPFL/M1/CS-433_Machine_learning/my-coursework/projects/project2/data/bids/tuh/sub-000/ses-00/eeg/"
print(getSeizureTimes(root + "sub-000_ses-00_task-szMonitoring_run-01_eeg.edf"))
print(getSeizureTimes(root + "../../ses-02/eeg/sub-000_ses-02_task-szMonitoring_run-01_eeg.edf"))