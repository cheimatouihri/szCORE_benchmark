# NOT FROM THE AUTHORS: copies a SzCORE/BIDS folder (19 channels, average reference) with every recording turned into
# the 18 bipolar channels of SzCORE's CHB-MIT, in the same order, with SzCORE's own converter (epilepsy2bids), so models
# trained on the copy can be scored on CHB-MIT.
# usage: python experiments/tusz_to_bipolar.py <bids_root> <out_root>
import sys, os, glob, shutil
from epilepsy2bids.eeg import Eeg

src, dst = sys.argv[1:3]
shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.edf'), dirs_exist_ok=True)  # events.tsv etc. unchanged
for f in sorted(glob.glob(f'{src}/sub-*/ses-*/eeg/*_eeg.edf')):
    out = dst + f[len(src):]
    if not os.path.exists(out):  # lets an interrupted run continue
        eeg = Eeg.loadEdf(f)  # the 19 electrodes of the 10-20 system, found by name
        eeg.reReferenceToBipolar()  # double banana: Fp1-F3, F3-C3, ..., T6-O2
        eeg.saveEdf(out)
        print(out)
