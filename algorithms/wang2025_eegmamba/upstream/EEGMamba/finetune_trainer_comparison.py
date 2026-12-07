import copy
import os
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

        # NOTE (reproduction): the authors' code selects the best epoch on the TEST set (val_eval is built on
        # data_loader['test']). We keep that object unchanged so train_for_multiclass / train_for_regression behave
        # exactly as upstream, and add val_eval_fixed (built on the real validation set). train_for_binaryclass (the
        # CHB-MIT path) tracks both selections side by side so they can be compared.
        self.val_eval = Evaluator(params, self.data_loader['test'])  # original upstream behaviour (test set)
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

    def train_for_binaryclass(self):
        """Fine-tune and select the best epoch with two criteria, tracked side by side:

        - 'orig_test_selection': best ROC-AUC on the TEST set (the authors' code, since val_eval uses the test set).
        - 'fixed_val_selection' : best ROC-AUC on the VALIDATION set (the fix).

        Both selections come from the same training run (selection does not affect training), so the difference
        between them is purely the effect of the model-selection bug. Returns a dict with the per-epoch history and
        the final metrics of both selected models.
        """
        selections = {
            'orig_test_selection': {'evaluator': self.val_eval, 'label': 'TEST set (original upstream)'},
            'fixed_val_selection': {'evaluator': self.val_eval_fixed, 'label': 'VAL set (fixed)'},
        }
        for s in selections.values():
            s.update(roc_auc_best=0, best_epoch=None, best_state=None)

        history = []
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
            epoch_record = {'epoch': epoch + 1, 'train_loss': float(np.mean(losses)),
                            'lr': optim_state['param_groups'][0]['lr']}

            with torch.no_grad():
                print("Epoch {} : Training Loss: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                    epoch + 1, np.mean(losses), optim_state['param_groups'][0]['lr'], (timer() - start_time) / 60))
                for name, s in selections.items():
                    acc, pr_auc, roc_auc, cm = s['evaluator'].get_metrics_for_binaryclass(self.model)
                    epoch_record[name] = {'acc': float(acc), 'pr_auc': float(pr_auc), 'roc_auc': float(roc_auc)}
                    print("  [{}] selection metric on {}: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                        name, s['label'], acc, pr_auc, roc_auc))
                    print(cm)
                    if roc_auc > s['roc_auc_best']:
                        print("  [{}] roc_auc increasing....saving weights !! ".format(name))
                        s['roc_auc_best'] = roc_auc
                        s['best_epoch'] = epoch + 1
                        s['best_state'] = copy.deepcopy(self.model.state_dict())
            history.append(epoch_record)

        if not os.path.isdir(self.params.model_dir):
            os.makedirs(self.params.model_dir)

        results = {'history': history}
        with torch.no_grad():
            for name, s in selections.items():
                self.model.load_state_dict(s['best_state'])
                v_acc, v_pr, v_roc, v_cm = self.val_eval_fixed.get_metrics_for_binaryclass(self.model)
                acc, pr_auc, roc_auc, cm = self.test_eval.get_metrics_for_binaryclass(self.model)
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
