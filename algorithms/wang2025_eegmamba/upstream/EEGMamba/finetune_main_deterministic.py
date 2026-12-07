# Copy of finetune_main.py for BIT-EXACT DETERMINISTIC fine-tuning on CHB-MIT.
# Two runs with the same seed, on the same GPU model / driver / CUDA / PyTorch versions, produce bit-identical weights,
# metrics and predictions.
#
# Changes vs. finetune_main.py:
#   - Only the CHB-MIT path is kept (the deterministic backbone only exists for it, and importing the other
#     model_for_* files would import mamba_ssm and its Triton kernels).
#   - Model: models.model_for_chb_deterministic (pure-PyTorch Mamba2, see modules/mamba2_deterministic.py).
#     The pretrained weights load unchanged.
#   - Data: datasets.chb_dataset_reproducible (sorted file list, seeded shuffle generator).
#   - setup_seed additionally sets CUBLAS_WORKSPACE_CONFIG, cudnn.benchmark=False and
#     torch.use_deterministic_algorithms(True) (strict: any non-deterministic op raises instead of running).
#   - The final metrics of both model selections (see finetune_trainer.py) are written to --results_json.
import os

# Must be set before CUDA/cuBLAS is initialised for deterministic cuBLAS matmuls.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
import platform
import random

import numpy as np
import torch

from datasets import chb_dataset_reproducible
from finetune_trainer_comparison import Trainer
from models import model_for_chb_deterministic


def main():
    parser = argparse.ArgumentParser(description='Big model downstream (deterministic, CHB-MIT only)')
    parser.add_argument('--seed', type=int, default=3407, help='random seed (default: 0)')
    parser.add_argument('--cuda', type=int, default=6, help='cuda number (default: 1)')
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs (default: 5)')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for training (default: 32)')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=5e-2, help='weight decay (default: 1e-2)')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='optimizer (AdamW, SGD)')
    parser.add_argument('--clip_value', type=float, default=1, help='clip_value')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--classifier', type=str, default='all_patch_reps',
                        help='[all_patch_reps, all_patch_reps_twolayer, '
                             'all_patch_reps_onelayer, avgpooling_patch_reps]')

    """############ Downstream dataset settings ############"""
    parser.add_argument('--downstream_dataset', type=str, default='CHB-MIT', help='only CHB-MIT is supported')
    parser.add_argument('--datasets_dir', type=str,
                        default='/data/datasets/BigDownstream/Faced/processed',
                        help='datasets_dir')
    parser.add_argument('--num_of_classes', type=int, default=9, help='number of classes')
    parser.add_argument('--model_dir', type=str, default='/data/wjq/models_weights/Big/BigFaced', help='model_dir')
    """############ Downstream dataset settings ############"""

    parser.add_argument('--num_workers', type=int, default=16, help='num_workers (ignored, as upstream: loading runs '
                                                                    'in the main process)')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='label_smoothing')
    parser.add_argument('--multi_lr', type=bool, default=True,
                        help='multi_lr')  # set different learning rates for different modules
    parser.add_argument('--frozen', type=bool,
                        default=False, help='frozen')
    parser.add_argument('--use_pretrained_weights', type=bool,
                        default=True, help='use_pretrained_weights')
    parser.add_argument('--foundation_dir', type=str,
                        default='pretrained_weights/pretrained_EEGMamba.pth',
                        help='foundation_dir')
    parser.add_argument('--results_json', type=str, default=None,
                        help='where to write the final metrics (default: <model_dir>/results.json)')

    params = parser.parse_args()
    print(params)
    if params.downstream_dataset != 'CHB-MIT':
        raise ValueError('finetune_main_deterministic.py only supports --downstream_dataset CHB-MIT')

    setup_seed(params.seed)
    torch.cuda.set_device(params.cuda)
    print('The downstream dataset is {}'.format(params.downstream_dataset))
    load_dataset = chb_dataset_reproducible.LoadDataset(params)
    data_loader = load_dataset.get_data_loader()
    model = model_for_chb_deterministic.Model(params)
    t = Trainer(params, data_loader, model)
    results = t.train_for_binaryclass()

    results['seed'] = params.seed
    results['version'] = 'deterministic'
    results['environment'] = environment_info()
    results_json = params.results_json or os.path.join(params.model_dir, 'results.json')
    os.makedirs(os.path.dirname(os.path.abspath(results_json)), exist_ok=True)
    with open(results_json, 'w') as f:
        json.dump(results, f, indent=2)
    print('results written to ' + results_json)
    print('Done!!!!!')


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def environment_info():
    """Bit-exactness only holds for an identical software/hardware stack, so record it next to the results."""
    return {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
    }


if __name__ == '__main__':
    main()
