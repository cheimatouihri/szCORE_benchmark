# Adds epilepsy2bids (needed by shared/szcore_utils.py) to this algorithm's .venv without changing numpy/torch/scipy/mne.
set -e
P=algorithms/hassan2025_mreegwavenet/.venv/bin/pip
$P freeze > /tmp/freeze.txt
grep -iE '^(numpy|torch|scipy|mne)==' /tmp/freeze.txt > /tmp/c.txt
cat /tmp/c.txt
$P install -c /tmp/c.txt epilepsy2bids==0.0.7
