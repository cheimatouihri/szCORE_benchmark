# Train + select (robust ROC AUC) + evaluate one model (paper Sec. II-C, II-D, II-E, III)
# usage: python train.py --model {lstm,gru,ft,merged} [--montage {avg,bip}] [--seed 0]
import argparse, os, json, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

p = argparse.ArgumentParser()
p.add_argument('--data', default='data')
p.add_argument('--out', default='runs')
p.add_argument('--model', choices=['lstm', 'gru', 'ft', 'merged'], default='merged')
p.add_argument('--montage', choices=['avg', 'bip'], default='avg')
p.add_argument('--epochs', type=int, default=1000)
p.add_argument('--patience', type=int, default=1000, help='stop after this many epochs without a better robust AUC')
p.add_argument('--batch', type=int, default=256)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--ram', action='store_true', help='load the windows into memory instead of reading them from disk every epoch')
args = p.parse_args()
if args.model in ['ft', 'merged']:
    args.montage = 'avg'
name = f"{args.model}_{dict(ft='spec', merged='multi').get(args.model, args.montage)}_s{args.seed}"
run = f'{args.out}/{name}'
os.makedirs(run, exist_ok=True)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'  # MPS LSTM crashes on macOS 14


def load(split):
    m = np.load(f'{args.data}/{split}.npz')
    x = np.memmap(f'{args.data}/{split}_x.f16', np.float16, 'r').reshape(-1, 4, 512)
    return (np.array(x) if args.ram else x), m['y'], m['type']


(xtr, ytr, _), (xdv, ydv, _), (xev, yev, tev) = load('train'), load('dev'), load('eval')


# montages + log power spectrum from referential [P7, T7, P8, T8]; flip = left-right swap augmentation
def feats(xb, flip=None):
    x = torch.from_numpy(np.asarray(xb, np.float32)).to(dev)
    if flip is not None:
        x = torch.where(flip[:, None, None], x[:, [2, 3, 0, 1]], x)
    avg = x - x.mean(1, keepdim=True)
    bip = torch.stack([x[:, 0] - x[:, 1], x[:, 2] - x[:, 3], x[:, 0] - x[:, 2], x[:, 1] - x[:, 3]], 1)
    return avg if args.montage == 'avg' else bip, torch.log(torch.fft.rfft(avg).abs() ** 2 + 1e-6)


# 5-95 % robust scaler per channel and spectrum z-score, fitted on a training subsample
t, s = feats(xtr[np.sort(rng.choice(len(xtr), min(len(xtr), 20000), replace=False))])
q5, med, q95 = torch.tensor(np.percentile(t.cpu().numpy(), [5, 50, 95], axis=(0, 2)), dtype=torch.float32, device=dev)[..., None]
smu, ssd = s.mean(0), s.std(0) + 1e-6


def inputs(xb, flip=None):
    t, s = feats(xb, flip)
    t, s = ((t - med) / (q95 - q5)).clamp(-.5, .5), (s - smu) / ssd
    return {'lstm': (t,), 'gru': (t,), 'ft': (s,), 'merged': (t, s)}[args.model]


def conv(cin, cout, k, drop):
    return [nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(), nn.Dropout(drop)]


class Time(nn.Module):  # 1D-CNN + 2-layer BiLSTM/BiGRU, z_time = [mean(H), max(H)]
    dim = 512

    def __init__(self, rnn):
        super().__init__()
        self.cnn = nn.Sequential(*conv(4, 32, 7, .3), *conv(32, 64, 5, .3), *conv(64, 128, 3, .4))
        self.rnn = getattr(nn, rnn)(128, 128, num_layers=2, batch_first=True, bidirectional=True)

    def forward(self, x):
        h = self.rnn(self.cnn(x).transpose(1, 2))[0]
        return torch.cat([h.mean(1), h.amax(1)], 1)


class Spec(nn.Sequential):  # 4-layer 1D-CNN on the log power spectrum + adaptive average pooling
    dim = 1024

    def __init__(self):
        super().__init__(*conv(4, 32, 7, .3), *conv(32, 64, 5, .3), *conv(64, 128, 3, .3), *conv(128, 128, 3, .4),
                         nn.AdaptiveAvgPool1d(8), nn.Flatten())


class Net(nn.Module):  # branches -> concat (late fusion) -> FC head 256-64-2
    def __init__(self, branches):
        super().__init__()
        self.branches = nn.ModuleList(branches)
        n = sum(b.dim for b in branches)
        self.head = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Dropout(.4), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(.4), nn.Linear(64, 2))

    def forward(self, *xs):
        return self.head(torch.cat([b(x) for b, x in zip(self.branches, xs)], 1))


model = Net({'lstm': [Time('LSTM')], 'gru': [Time('GRU')], 'ft': [Spec()], 'merged': [Time('LSTM'), Spec()]}[args.model]).to(dev)
opt = torch.optim.AdamW(model.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'max', patience=50)
lossf = nn.CrossEntropyLoss(weight=torch.tensor([1., 10.], device=dev))
print(name, dev, f'{sum(p.numel() for p in model.parameters()):,} params, train/dev/eval windows {len(ytr)}/{len(ydv)}/{len(yev)}')


def predict(x):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(*inputs(x[i:i + 1024])).softmax(1)[:, 1].cpu().numpy() for i in range(0, len(x), 1024)])


# training; checkpoint = centre of the 3-epoch window with the best mean(AUC) - 0.5 * std(AUC)
aucs, prev, best, best_ep, best_state, start = [], None, -np.inf, 0, None, 1
last = f'{run}/last.pt'  # the state after the last finished epoch, so a stopped and restarted job continues from it
if os.path.exists(last):
    c = torch.load(last, map_location='cpu', weights_only=False)  # on the CPU: the RNG states must be CPU tensors
    model.load_state_dict(c['model'])
    opt.load_state_dict(c['opt'])
    sched.load_state_dict(c['sched'])
    aucs, prev, best, best_ep, start = c['aucs'], c['prev'], c['best'], c['best_ep'], c['epoch'] + 1
    best_state = torch.load(f'{run}/best.pt', map_location=dev) if os.path.exists(f'{run}/best.pt') else None
    rng.bit_generator.state = c['rng']
    torch.set_rng_state(c['torch_rng'])
    if dev == 'cuda':
        torch.cuda.set_rng_state_all(c['cuda_rng'])
    print(f'resuming after epoch {c["epoch"]}')
log = open(f'{run}/history.csv', 'a' if start > 1 else 'w')
if start == 1:
    log.write('epoch,loss,dev_auc,robust_auc,lr\n')
for ep in range(start, args.epochs + 1):
    model.train()
    perm, total = rng.permutation(len(ytr)), 0
    for i in range(0, len(perm), args.batch):
        b = np.sort(perm[i:i + args.batch])
        loss = lossf(model(*inputs(xtr[b], torch.rand(len(b), device=dev) < .5)), torch.as_tensor(ytr[b], device=dev).long())
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(b)
    aucs.append(roc_auc_score(ydv, predict(xdv)))
    sched.step(aucs[-1])
    robust = np.mean(aucs[-3:]) - .5 * np.std(aucs[-3:]) if ep >= 3 else np.nan
    if robust > best:
        best, best_ep, best_state = robust, ep - 1, prev
        torch.save(best_state, f'{run}/best.pt')
    prev = {k: v.detach().clone() for k, v in model.state_dict().items()}
    log.write(f'{ep},{total / len(ytr):.5f},{aucs[-1]:.5f},{robust:.5f},{opt.param_groups[0]["lr"]:.1e}\n')
    log.flush()
    print(f'epoch {ep} loss {total / len(ytr):.4f} dev AUC {aucs[-1]:.4f} robust {robust:.4f}')
    torch.save({'epoch': ep, 'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                'aucs': aucs, 'prev': prev, 'best': best, 'best_ep': best_ep, 'rng': rng.bit_generator.state,
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if dev == 'cuda' else None},
               last + '.tmp')
    os.replace(last + '.tmp', last)  # written then renamed, so a stop during saving cannot leave a broken file
    if ep - best_ep > args.patience:
        break

# evaluation: threshold maximising balanced accuracy on dev, applied to eval
model.load_state_dict(best_state or prev)
pdv, pev = predict(xdv), predict(xev)
np.savez(f'{run}/pred.npz', dev=pdv, eval=pev, y_dev=ydv, y_eval=yev, type_eval=tev)
fpr, tpr, thr = roc_curve(ydv, pdv)
th = thr[np.argmax(tpr - fpr)]


def metrics(y, pr, th):
    sens, spec = (pr[y == 1] >= th).mean(), (pr[y == 0] < th).mean()
    return {'bacc': (sens + spec) / 2, 'sens': sens, 'spec': spec, 'auc': roc_auc_score(y, pr)}


# seizure-type sensitivity at ~75 % specificity on eval (Table IV)
th75 = np.quantile(pev[yev == 0], .75)
groups = {'overall': yev == 1, 'focal': np.isin(tev, ['fnsz', 'cpsz']), 'generalized': np.isin(tev, ['gnsz', 'tnsz', 'tcsz', 'absz'])}
res = {'name': name, 'args': vars(args), 'epoch': best_ep, 'threshold': th, 'dev': metrics(ydv, pdv, th), 'eval': metrics(yev, pev, th),
       'types': {k: (pev[m] >= th75).mean() if m.any() else None for k, m in groups.items()}}
json.dump(res, open(f'{run}/results.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
