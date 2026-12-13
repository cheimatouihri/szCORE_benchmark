import copy
import os
import random
from timeit import default_timer as timer

import numpy as np
import torch
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss, MSELoss
from tqdm import tqdm

from finetune_evaluator import Evaluator


class Trainer(object):
    def __init__(self, params, data_loader, model):
        self.params = params
        self.data_loader = data_loader

        # NOTE (reproduction): the authors' original code selected the best epoch on the TEST set (val_eval is built 
        # on data_loader['test']). They fixed this after we reported it via GitHub issue.
        # Because we did not know at first which way they ran the code to obtain the published results,
        # we keep variable self.val_eval unchanged for comparison, and add val_eval_fixed (built 
        # on the real validation set) to use in train_for_binaryclass().
        self.val_eval = Evaluator(params, self.data_loader['test'])  # original typo behavior (test set)
        self.val_eval_fixed = Evaluator(params, self.data_loader['val'])  # fixed: validation set
        self.test_eval = Evaluator(params, self.data_loader['test'])

        self.model = model.cuda()
        if self.params.downstream_dataset in ['FACED', 'SEED-V', 'PhysioNet-MI', 'ISRUC', 'BCIC2020-3', 'TUEV', 'BCIC-IV-2a']:
            self.criterion = CrossEntropyLoss(label_smoothing=self.params.label_smoothing).cuda()
        elif self.params.downstream_dataset in ['SHU-MI', 'CHB-MIT', 'Mumtaz2016', 'MentalArithmetic', 'TUAB']:
            self.criterion = BCEWithLogitsLoss().cuda()
        elif self.params.downstream_dataset == 'SEED-VIG':
            self.criterion = MSELoss().cuda()

        self.best_model_states = None

        backbone_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)

                if params.frozen:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                other_params.append(param)

        if self.params.optimizer == 'AdamW':
            if self.params.multi_lr: # set different learning rates for different modules
                self.optimizer = torch.optim.AdamW([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5}
                ], weight_decay=self.params.weight_decay)
            else:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.params.lr,
                                                   weight_decay=self.params.weight_decay)
        else:
            if self.params.multi_lr:
                self.optimizer = torch.optim.SGD([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': self.params.lr * 5}
                ],  momentum=0.9, weight_decay=self.params.weight_decay)
            else:
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.params.lr, momentum=0.9,
                                                 weight_decay=self.params.weight_decay)

        self.data_length = len(self.data_loader['train'])
        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.params.epochs * self.data_length, eta_min=1e-6
        )
        print(self.model)

    def train_for_multiclass(self):
        f1_best = 0
        kappa_best = 0
        acc_best = 0
        cm_best = None
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                if self.params.downstream_dataset == 'ISRUC':
                    print(x)
                    loss = self.criterion(pred.transpose(1, 2), y)
                else:
                    loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                acc, kappa, f1, cm = self.val_eval.get_metrics_for_multiclass(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        kappa,
                        f1,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                print(cm)
                if kappa > kappa_best:
                    print("kappa increasing....saving weights !! ")
                    print("Val Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                        acc,
                        kappa,
                        f1,
                    ))
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    kappa_best = kappa
                    f1_best = f1
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            acc, kappa, f1, cm = self.test_eval.get_metrics_for_multiclass(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                    acc,
                    kappa,
                    f1,
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_acc_{:.5f}_kappa_{:.5f}_f1_{:.5f}.pth".format(best_f1_epoch, acc, kappa, f1)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def _shuffle_generator(self):
        """ Gets the seeded generator that drives the train shuffle (on the DataLoader or on its sampler). 
            Added for automatic resumption of training jobs on RCP.
        """
        loader = self.data_loader['train']
        g = getattr(loader, 'generator', None)
        if g is None:
            g = getattr(getattr(loader, 'sampler', None), 'generator', None)
        return g

    def _save_checkpoint(self, next_epoch, selections, history):
        """ Resumable end-of-epoch checkpoint (hardcoded path), written atomically.
            Added for automatic resumption of training jobs on RCP.
        """
        os.makedirs(self.params.model_dir, exist_ok=True)
        gen = self._shuffle_generator()
        state = {
            'next_epoch': next_epoch,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.optimizer_scheduler.state_dict(),
            'selections': {n: {k: s[k] for k in ('roc_auc_best', 'best_epoch', 'best_state')}
                           for n, s in selections.items()},
            'history': history,
            'rng': {
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all(),
                'numpy': np.random.get_state(),
                'python': random.getstate(),
                'shuffle_generator': gen.get_state() if gen is not None else None,
            },
        }
        path = os.path.join(self.params.model_dir, 'last_checkpoint.pt')
        torch.save(state, path + '.tmp')
        os.replace(path + '.tmp', path)  # atomic: a kill mid-write never corrupts the previous checkpoint

    def _load_checkpoint(self, selections, history):
        """ Resumes from the checkpoint if it exists. Returns the epoch to start from (0 if none).
            Added for automatic resumption of training jobs on RCP.
        """
        path = os.path.join(self.params.model_dir, 'last_checkpoint.pt')
        if not os.path.exists(path):
            return 0
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.optimizer_scheduler.load_state_dict(ckpt['scheduler'])
        for n, s in selections.items():
            s.update(ckpt['selections'][n])
        history.extend(ckpt['history'])
        rng = ckpt['rng']
        torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state_all(rng['cuda'])
        np.random.set_state(rng['numpy'])
        random.setstate(rng['python'])
        gen = self._shuffle_generator()
        if gen is not None and rng['shuffle_generator'] is not None:
            gen.set_state(rng['shuffle_generator'])
        print("Resumed from {} at epoch {}".format(path, ckpt['next_epoch'] + 1))
        return ckpt['next_epoch']

    def train_for_binaryclass(self):
        """
        Fine-tunes and selects model version from epoch with highest AUROC score.
        Outputs model version from epoch with best AUROC at the end.
        Updates best model version seen so far (based on AUROC score) according to two criteria, for comparison:
        - 'orig_test_selection': Typo behavior from original code. After each epoch, take metrics on TEST set.
        - 'fixed_val_selection': Fixed version. After each epoch, take metrics on VALIDATION set.

        The bug concerns only model selection between epochs. Training is unaffected.
        Returns a dict with the per-epoch history and the final metrics of both selected models.
        """
        # define the two selection criteria; each tracks its own best epoch and weights
        selections = {
            'orig_test_selection': {'evaluator': self.val_eval, 'label': 'TEST set (original upstream)'},
            'fixed_val_selection': {'evaluator': self.val_eval_fixed, 'label': 'VAL set (fixed)'},
        }
        for s in selections.values():
            s.update(roc_auc_best=0, best_epoch=None, best_state=None)

        history = []
        # load saved checkpoint if resuming interrupted job
        start_epoch = self._load_checkpoint(selections, history)
        # loop for each fine-tuning epoch
        for epoch in range(start_epoch, self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            # loop over each training batch
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                # forward pass (generate prediction)
                pred = self.model(x)
                # compute loss
                loss = self.criterion(pred, y)
                # backpropagate
                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()
            epoch_record = {'epoch': epoch + 1, 'train_loss': float(np.mean(losses)),
                            'lr': optim_state['param_groups'][0]['lr']}

            with torch.no_grad():
                print("Epoch {} : Training Loss: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                    epoch + 1, np.mean(losses), optim_state['param_groups'][0]['lr'], (timer() - start_time) / 60))
                # get metrics for each selection criterion (original and fixed)
                for name, s in selections.items():
                    acc, pr_auc, roc_auc, cm = s['evaluator'].get_metrics_for_binaryclass(self.model)
                    epoch_record[name] = {'acc': float(acc), 'pr_auc': float(pr_auc), 'roc_auc': float(roc_auc)}
                    print("  [{}] selection metric on {}: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                        name, s['label'], acc, pr_auc, roc_auc))
                    print(cm)
                    # check if this epoch's AUROC beats the best we have seen so far
                    if roc_auc > s['roc_auc_best']:
                        # if yes, save this epoch's AUROC and model version
                        print("  [{}] roc_auc increasing....saving weights !! ".format(name))
                        s['roc_auc_best'] = roc_auc
                        s['best_epoch'] = epoch + 1
                        s['best_state'] = copy.deepcopy(self.model.state_dict())
            history.append(epoch_record)
            # save checkpoint for this epoch in case it's needed to resume interrupted job
            self._save_checkpoint(epoch + 1, selections, history)

        if not os.path.isdir(self.params.model_dir):
            os.makedirs(self.params.model_dir)

        # output results after all fine-tuning epochs are complete
        results = {'history': history}
        with torch.no_grad():
            # final metrics for each selection criterion
            for name, s in selections.items():
                # load best model, according to this selection criterion
                self.model.load_state_dict(s['best_state'])
                v_acc, v_pr, v_roc, v_cm = self.val_eval_fixed.get_metrics_for_binaryclass(self.model)
                acc, pr_auc, roc_auc, cm = self.test_eval.get_metrics_for_binaryclass(self.model)
                # print final metrics
                print("***************************Test results [{}]************************".format(name))
                print("Selected epoch {} (best roc_auc on {})".format(s['best_epoch'], s['label']))
                print("Val  Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(v_acc, v_pr, v_roc))
                print("Test Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(acc, pr_auc, roc_auc))
                print(cm)
                model_path = self.params.model_dir + "/{}_epoch{}_acc_{:.5f}_pr_{:.5f}_roc_{:.5f}.pth".format(
                    name, s['best_epoch'], acc, pr_auc, roc_auc)
                torch.save(self.model.state_dict(), model_path)
                print("model save in " + model_path)
                results[name] = {
                    'best_epoch': s['best_epoch'],
                    'val': {'acc': float(v_acc), 'pr_auc': float(v_pr), 'roc_auc': float(v_roc)},
                    'test': {'acc': float(acc), 'pr_auc': float(pr_auc), 'roc_auc': float(roc_auc),
                             'confusion_matrix': cm.tolist()},
                    'checkpoint': model_path,
                }

        b, f = results['orig_test_selection'], results['fixed_val_selection']
        print("***************************Comparison************************")
        print("{:<22} {:>6} {:>9} {:>9} {:>9}".format('selection', 'epoch', 'test_acc', 'test_pr', 'test_roc'))
        for name, r in (('orig_test_selection', b), ('fixed_val_selection', f)):
            print("{:<22} {:>6} {:>9.5f} {:>9.5f} {:>9.5f}".format(
                name, r['best_epoch'], r['test']['acc'], r['test']['pr_auc'], r['test']['roc_auc']))
        return results

    def train_for_regression(self):
        corrcoef_best = 0
        r2_best = 0
        rmse_best = 0
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader['train'], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            with torch.no_grad():
                corrcoef, r2, rmse = self.val_eval.get_metrics_for_regression(self.model)
                print(
                    "Epoch {} : Training Loss: {:.5f}, corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        corrcoef,
                        r2,
                        rmse,
                        optim_state['param_groups'][0]['lr'],
                        (timer() - start_time) / 60
                    )
                )
                if r2 > r2_best:
                    print("r2 increasing....saving weights !! ")
                    print("Val Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                        corrcoef,
                        r2,
                        rmse,
                    ))
                    best_r2_epoch = epoch + 1
                    corrcoef_best = corrcoef
                    r2_best = r2
                    rmse_best = rmse
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            corrcoef, r2, rmse = self.test_eval.get_metrics_for_regression(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                    corrcoef,
                    r2,
                    rmse,
                )
            )

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = self.params.model_dir + "/epoch{}_corrcoef_{:.5f}_r2_{:.5f}_rmse_{:.5f}.pth".format(best_r2_epoch, corrcoef, r2, rmse)
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)