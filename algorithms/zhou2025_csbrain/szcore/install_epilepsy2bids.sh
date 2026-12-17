#!/bin/bash
# Adds epilepsy2bids (used by szcore_predict.py) to .venv without changing numpy, torch, scipy or mne.
# Run from algorithms/zhou2025_csbrain; the setup stage does this.
set -e
P=.venv/bin/pip
$P freeze | grep -iE '^(numpy|torch|scipy|mne)==' > /tmp/csbrain_constraints.txt
$P install -c /tmp/csbrain_constraints.txt epilepsy2bids==0.0.7