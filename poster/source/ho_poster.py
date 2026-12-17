"""Figures and numbers for the right column of poster.tex (the half of the poster based on Ho et al., 2020).

    python ho_poster.py            # the two figures, figs/fig_ho_weighting.pdf and figs/fig_ho_class.pdf (about a minute)
    python ho_poster.py numbers    # also prints the column's numbers (about five minutes on a laptop CPU)

The numbers printed are those of Figures 3 and 4, Table 2, the bound columns of Table 3 and Section 4 of the column.
Two results come from dsm_project.ipynb instead: the Fréchet distances and copies of Table 3 (notebook Section 8)
and the Langevin mixture weights quoted in Section 2 (notebook Section 4, results/langevin_weights.npz).
The same experiments, with the same seeds and numbers, are Section 9 of dsm_project.ipynb.
Uses ../../results/digits_ncsn.pt, the digits model cached by dsm_project.ipynb.
"""
import math, os, sys, time
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
FIGS = os.path.join(HERE, "figs")
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
D = torch.float64

# ---------------------------------------------------------------- style: palette of the notebook, serif text like the other poster figures
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
for path in ["/usr/share/fonts/opentype/linux-libertine/LinLibertine_R.otf",
             "/usr/share/fonts/opentype/linux-libertine/LinLibertine_RI.otf"]:
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Libertinus Serif", "Linux Libertine O", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 20, "axes.labelsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "legend.fontsize": 18, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 3, "lines.markersize": 9,
    "legend.frameon": False,
})

# ---------------------------------------------------------------- DDPM schedule of Ho et al. (linear betas, T = 1000)
T = 1000
betas = torch.linspace(1e-4, 0.02, T, dtype=D); alphas = 1 - betas
abar = torch.cumprod(alphas, 0); abar_prev = torch.cat([torch.ones(1, dtype=D), abar[:-1]])
sig = torch.sqrt((1 - abar) / abar)                  # noise level sigma_t of step t (index t-1): x_t / sqrt(abar_t) = x_0 + sigma_t eps
btil = betas * (1 - abar_prev) / (1 - abar)          # reverse variance beta~_t (Ho's lower choice)
w = torch.empty(T, dtype=D)                          # weight of E||eps - eps_theta||^2 in the bound, reverse variance beta~_t
w[0] = 1 / (2 * alphas[0])                           # t = 1: Gaussian decoder with variance beta_1
w[1:] = betas[1:] ** 2 / (2 * btil[1:] * alphas[1:] * (1 - abar[1:]))


def t_axis(ax, ts):
    # top axis with the DDPM step t that corresponds to each noise level
    top = ax.twiny()
    top.set_xscale("log"); top.set_xlim(ax.get_xlim())
    top.set_xticks([float(sig[t - 1]) for t in ts]); top.set_xticklabels([str(t) for t in ts])
    top.minorticks_off(); top.grid(False)
    top.spines["top"].set_visible(True); top.spines["top"].set_color(MUTED); top.spines["top"].set_linewidth(1.2)
    top.set_xlabel("DDPM step $t$", labelpad=8)
    return top


def fig_weighting():
    s = sig.numpy(); width = np.diff(np.log(s))      # width in log sigma of the steps t = 2..T
    wn = (w / w.sum()).numpy()
    fig, ax = plt.subplots(figsize=(11.9, 3.3))
    ax.axvspan(0.3, 3.0, color=GRID, lw=0, zorder=0)
    ax.text(0.95, 0.97, "class decided\n(Figure 4)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            color=MUTED, fontsize=17)
    ax.plot(s[1:], wn[1:] / width, color=C1, label="variational bound (5)")
    ax.plot(s[1:], (1 / T) / width, color=C2, label=r"$L_{\mathrm{simple}}$ of Ho et al.")
    ax.set_xscale("log"); ax.set_xlim(s[1], s[-1]); ax.set_ylim(0, 0.3)
    ax.set_xlabel(r"noise level $\sigma$  (data in $[-1,1]$)")
    ax.set_ylabel(r"weight per unit of $\log\sigma$")
    ax.legend(loc="upper right")
    t_axis(ax, [2, 10, 50, 100, 250, 500, 1000])
    fig.savefig(os.path.join(FIGS, "fig_ho_weighting.pdf"), bbox_inches="tight")
    plt.close(fig)


def shares():
    s = sig.numpy(); wn = (w / w.sum()).numpy()
    out = {}
    for lo, hi in [(0, 0.3), (0.3, 3), (3, np.inf)]:
        m = (s >= lo) & (s < hi)
        out[(lo, hi)] = (wn[m].sum(), m.mean())
    t_lo, t_hi = np.where((s >= 0.3) & (s <= 3))[0][[0, -1]] + 1
    return out, (t_lo, t_hi), int(np.argmin(abs(s - 1))) + 1


# ---------------------------------------------------------------- digits: the notebook's noise-conditional network
class NCSN(nn.Module):
    # s(x, sigma) = f([x, log sigma]) / sigma, as in dsm_project.ipynb
    def __init__(self, d=2, h=128, depth=3):
        super().__init__()
        layers, wd = [], d + 1
        for _ in range(depth):
            layers += [nn.Linear(wd, h), nn.SiLU()]; wd = h
        self.f = nn.Sequential(*layers, nn.Linear(h, d))
    def forward(self, x, sigma):
        s = torch.as_tensor(sigma, dtype=x.dtype)
        s = s.expand(x.shape[0]).reshape(-1, 1) if s.dim() == 0 else s.reshape(-1, 1)
        return self.f(torch.cat([x, torch.log(s)], 1)) / s


def kde_score(x, data, sigma, chunk=2048):
    # exact minimiser of the DSM loss on the training set: score of the Gaussian KDE with bandwidth sigma
    out = []
    for xs in x.split(chunk):
        wts = torch.softmax(-torch.cdist(xs, data) ** 2 / (2 * sigma**2), dim=1)
        out.append((wts @ data - xs) / sigma**2)
    return torch.cat(out)


D_MIN, D_MAX = 0.02, 15.0


def digits_setup():
    digits = load_digits()
    X = torch.tensor(digits.data, dtype=torch.float32) / 16 * 2 - 1
    y = torch.tensor(digits.target)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    tr, te = perm[:1500], perm[1500:]
    net = NCSN(d=64, h=512, depth=4)
    net.load_state_dict(torch.load(os.path.join(REPO, "results", "digits_ncsn.pt")))
    torch.manual_seed(0)                              # same evaluation classifier as the notebook
    clf = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 10))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(3000):
        loss = nn.functional.cross_entropy(clf(X[tr]), y[tr]); opt.zero_grad(); loss.backward(); opt.step()
    knn = KNeighborsClassifier(5).fit(X[tr].numpy(), y[tr].numpy())
    return X[tr], y[tr], X[te], y[te], net, clf, knn


@torch.no_grad()
def regenerate(net, x, s_start, g, steps_per_decade=60):
    # noise x to level s_start, then reverse diffusion down to D_MIN and a final denoising step
    L = max(2, int(steps_per_decade * math.log10(s_start / D_MIN)) + 1)
    sigmas = list(np.geomspace(s_start, D_MIN, L))
    x = x + s_start * torch.randn(x.shape, generator=g)
    for i in range(len(sigmas) - 1):
        v = sigmas[i] ** 2 - sigmas[i + 1] ** 2
        x = x + v * net(x, sigmas[i]) + math.sqrt(v) * torch.randn(x.shape, generator=g)
    return (x + sigmas[-1] ** 2 * net(x, sigmas[-1])).clamp(-1, 1)


SIG_CLASS = [0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.5, 7.0, 15.0]


def class_kept(net, clf, knn, X0, Y0, nrep=8):
    out = []
    for s in SIG_CLASS:
        g = torch.Generator().manual_seed(int(s * 1000))
        xr = regenerate(net, X0.repeat_interleave(nrep, 0), s, g)
        with torch.no_grad():
            pm = clf(xr).argmax(1)
        pk = torch.tensor(knn.predict(xr.numpy()))
        yy = Y0.repeat_interleave(nrep)
        out.append(((pm == yy).float().mean().item(), (pk == yy).float().mean().item()))
    return np.array(out)


def fig_class(net, clf, knn, Xte, yte, strip_index=None):
    kept = class_kept(net, clf, knn, Xte[:150], yte[:150])
    if strip_index is None:
        strip_index = int(np.where(yte.numpy() == 2)[0][0])
    strip_sig = [0.3, 1.0, 3.0]
    rows = []
    for k, s in enumerate(strip_sig):
        g = torch.Generator().manual_seed(100 + k)
        rows.append(regenerate(net, Xte[strip_index:strip_index + 1].repeat(8, 1), s, g))
    fig = plt.figure(figsize=(14.6, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.2)
    ax = fig.add_subplot(gs[0])
    ax.axvspan(0.3, 3.0, color=GRID, lw=0, zorder=0)
    ax.axhline(0.1, ls=":", color=MUTED, lw=2)
    ax.text(14.5, 0.12, "chance", ha="right", va="bottom", color=MUTED, fontsize=17)
    ax.plot(SIG_CLASS, kept[:, 0], "-o", color=C1, label="MLP classifier")
    ax.plot(SIG_CLASS, kept[:, 1], "--s", color=C2, label="5-NN classifier")
    ax.set_xscale("log"); ax.set_xlim(0.08, 19); ax.set_ylim(0, 1.04)
    ax.set_xlabel(r"noise level $\sigma$ before regeneration"); ax.set_ylabel("class kept")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    t_axis(ax, [50, 100, 250, 500, 750])
    # strip: the held-out digit, then 8 regenerations from each noise level
    gap = 3
    im = -np.ones((len(rows) * 9 - 1, 8 + gap + 8 * 9 - 1))
    for r, reg in enumerate(rows):
        im[r * 9:r * 9 + 8, 0:8] = Xte[strip_index].reshape(8, 8).numpy()
        for c in range(8):
            x0 = 8 + gap + 9 * c
            im[r * 9:r * 9 + 8, x0:x0 + 8] = reg[c].reshape(8, 8).numpy()
    bx = fig.add_subplot(gs[1])
    bx.imshow(im, cmap="gray_r", vmin=-1, vmax=1, interpolation="nearest")
    bx.axis("off")
    for r, s in enumerate(strip_sig):
        bx.text(-1.5, r * 9 + 3.5, rf"$\sigma={s:g}$", ha="right", va="center", fontsize=18)
    bx.text(3.5, -1.2, "digit", ha="center", va="bottom", fontsize=18)
    bx.text(8 + gap + 35.5, -1.2, "8 regenerations", ha="center", va="bottom", fontsize=18)
    fig.savefig(os.path.join(FIGS, "fig_ho_class.pdf"), bbox_inches="tight")
    plt.close(fig)
    return kept


trapezoid = getattr(np, "trapezoid", None) or np.trapz      # numpy >= 2 renamed trapz


@torch.no_grad()
def bound_digits(score, X, npts=121, reps=8, seed=21):
    # diffusion term of the variational bound in VE form: int E||eps - eps_hat(x + sigma eps, sigma)||^2 d log sigma,
    # trapezoid rule in log sigma over the network's training range [D_MIN, D_MAX]
    lsig = np.linspace(math.log(D_MIN), math.log(D_MAX), npts)
    g = torch.Generator().manual_seed(seed); per_img = []
    for ls in lsig:
        s = math.exp(ls); acc = torch.zeros(len(X))
        for _ in range(reps):
            e = torch.randn(X.shape, generator=g)
            acc += ((e + s * score(X + s * e, s)) ** 2).sum(1) / reps
        per_img.append(acc)
    per_img = torch.stack(per_img).numpy()                    # (noise levels, images)
    return trapezoid(per_img, lsig, axis=0).mean(), np.exp(lsig), per_img.mean(1)


# ---------------------------------------------------------------- 2D mixture of the left column, scaled to about [-1, 1]
class GMM:
    def __init__(self, means, covs, weights):
        self.mu = torch.tensor(means, dtype=D); self.cov = torch.tensor(covs, dtype=D)
        self.w = torch.tensor(weights, dtype=D); self.w /= self.w.sum(); self.K, self.d = self.mu.shape
    def sample(self, n, gen=None):
        k = torch.multinomial(self.w, n, replacement=True, generator=gen)
        L = torch.linalg.cholesky(self.cov); z = torch.randn(n, self.d, generator=gen, dtype=D)
        return self.mu[k] + torch.einsum("nij,nj->ni", L[k], z)
    def _terms(self, x, sigma):
        C = self.cov + sigma**2 * torch.eye(self.d, dtype=D); Ci = torch.linalg.inv(C)
        diff = x[:, None, :] - self.mu[None]
        maha = torch.einsum("nki,kij,nkj->nk", diff, Ci, diff)
        logn = -0.5 * maha - 0.5 * torch.logdet(C) - 0.5 * self.d * math.log(2 * math.pi)
        return diff, Ci, logn + torch.log(self.w)
    def log_prob(self, x, sigma=0.0):
        return torch.logsumexp(self._terms(x, sigma)[2], 1)
    def resp(self, x, sigma=0.0):
        return torch.softmax(self._terms(x, sigma)[2], 1)
    def score(self, x, sigma=0.0):
        diff, Ci, lj = self._terms(x, sigma); r = torch.softmax(lj, 1)
        return -torch.einsum("nk,kij,nkj->ni", r, Ci, diff)


CS = 4.0
pY = GMM(means=(torch.tensor([[3.0, 0.0], [-1.5, 2.6], [-1.5, -2.6]]) / CS).tolist(),
         covs=(torch.tensor([[[0.5, 0.3], [0.3, 0.4]], [[0.2, 0.0], [0.0, 0.6]], [[0.4, -0.2], [-0.2, 0.3]]]) / CS**2).tolist(),
         weights=[0.5, 0.3, 0.2])


def eps_star(xt, t):
    # exact optimal noise predictor at step t (index), from the exact score of the noised mixture
    return -sig[t] * pY.score(xt / math.sqrt(abar[t]), float(sig[t]))


class EpsNet(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t):
        return self.f(torch.cat([x, torch.log(sig[t]).float()[:, None]], 1))


def train_eps(data, mode, h=32, steps=8000, bs=512, lr=2e-3, seed=0):
    # mode: "simple" (L_simple), "vlb_w" (bound, t uniform, weights w_t), "vlb_is" (bound, t drawn proportional to w_t)
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    net = EpsNet(h); opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    probs = (w / w.sum()).float(); wn = (w / w.mean()).float()
    for _ in range(steps):
        x0 = data[torch.randint(len(data), (bs,), generator=g)]
        t = (torch.multinomial(probs, bs, replacement=True, generator=g) if mode == "vlb_is"
             else torch.randint(T, (bs,), generator=g))
        e = torch.randn(x0.shape, generator=g)
        xt = torch.sqrt(abar[t]).float()[:, None] * x0 + torch.sqrt(1 - abar[t]).float()[:, None] * e
        l = ((net(xt, t) - e) ** 2).sum(1)
        loss = (wn[t] * l).mean() if mode == "vlb_w" else l.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net


@torch.no_grad()
def bound_2d(model, y0, g):
    # bound with reverse variances beta~_t: L_T + decoder normaliser + sum_t w_t E||eps - eps_model||^2,
    # and the excess error E||eps_model - eps*||^2 at every step
    n, d = y0.shape; tot = torch.zeros(n, dtype=D); exc = torch.zeros(T, dtype=D); mse = torch.zeros(T, dtype=D)
    for t in range(T):
        tt = torch.full((n,), t, dtype=torch.long)
        e = torch.randn(n, d, generator=g, dtype=D)
        xt = math.sqrt(abar[t]) * y0 + math.sqrt(1 - abar[t]) * e
        es = eps_star(xt, t); em = es if model is None else model(xt.float(), tt).double()
        tot += w[t] * ((e - em) ** 2).sum(1); exc[t] = ((em - es) ** 2).sum(1).mean(); mse[t] = ((e - em) ** 2).sum(1).mean()
    LT = 0.5 * (d * (1 - abar[-1]) - d + abar[-1] * (y0 ** 2).sum(1) - d * math.log(1 - abar[-1]))
    return (LT + 0.5 * d * math.log(2 * math.pi * betas[0]) + tot).mean().item(), exc, mse, LT.mean().item()


@torch.no_grad()
def sample_2d(model, n, g):
    # Ho et al.'s Algorithm 2, reverse variance beta_t
    x = torch.randn(n, 2, generator=g, dtype=D)
    for t in range(T - 1, -1, -1):
        tt = torch.full((n,), t, dtype=torch.long)
        e = eps_star(x, t) if model is None else model(x.float(), tt).double()
        x = (x - betas[t] / math.sqrt(1 - abar[t]) * e) / math.sqrt(alphas[t])
        if t > 0:
            x = x + math.sqrt(betas[t]) * torch.randn(n, 2, generator=g, dtype=D)
    return x


def mmd2(y, ell=0.1):
    # unbiased squared MMD (Gaussian kernel) between samples y and the exact mixture, expectations in closed form
    m, d = y.shape; c = (2 * math.pi * ell**2) ** (d / 2)
    kyy = sum(torch.exp(-torch.cdist(ys, y) ** 2 / (2 * ell**2)).sum().item() for ys in y.split(1000))
    kyy = (kyy - m) / (m * (m - 1))
    kyp = c * pY.log_prob(y, ell).exp().mean().item()
    S = pY.cov[:, None] + pY.cov[None] + ell**2 * torch.eye(d, dtype=D)
    diff = pY.mu[:, None] - pY.mu[None]
    logN = (-0.5 * torch.einsum("jki,jkil,jkl->jk", diff, torch.linalg.inv(S), diff)
            - 0.5 * torch.logdet(S) - 0.5 * d * math.log(2 * math.pi))
    kpp = c * (pY.w[:, None] * pY.w[None] * logN.exp()).sum().item()
    return kyy - 2 * kyp + kpp


@torch.no_grad()
def bound_exact_per_sample(y0, var, g):
    # bound of each point with the exact eps*, reverse variance var_t for t >= 2, Gaussian decoder with variance beta_1
    n, d = y0.shape; c = betas ** 2 / (alphas * (1 - abar)); tot = torch.zeros(n, dtype=D)
    for t in range(T):
        e = torch.randn(n, d, generator=g, dtype=D)
        m = ((e - eps_star(math.sqrt(abar[t]) * y0 + math.sqrt(1 - abar[t]) * e, t)) ** 2).sum(1)
        if t == 0:
            tot += 0.5 * d * math.log(2 * math.pi * betas[0]) + m / (2 * alphas[0])
        else:
            tot += 0.5 * (d * btil[t] / var[t] - d + d * torch.log(var[t] / btil[t]) + c[t] * m / var[t])
    return tot + 0.5 * (d * (1 - abar[-1]) - d + abar[-1] * (y0 ** 2).sum(1) - d * math.log(1 - abar[-1]))


def numbers_2d(seeds=range(6)):
    data = pY.sample(10000, gen=torch.Generator().manual_seed(10000)).float()
    y_test = pY.sample(4000, gen=torch.Generator().manual_seed(123))
    b_star = bound_2d(None, y_test, torch.Generator().manual_seed(77))[0]
    # tightness of the bound with the exact score, for Ho's two reverse variances, paired with the exact NLL of the same points
    y0 = pY.sample(20000, gen=torch.Generator().manual_seed(11)); nll = -pY.log_prob(y0)
    for name, var in [("beta~_t", btil), ("beta_t", betas)]:
        gap = bound_exact_per_sample(y0, var, torch.Generator().manual_seed(13)) - nll
        print(f"[2D] exact score, reverse variance {name}: bound - exact NLL = {gap.mean().item():.4f} "
              f"+- {gap.std().item() / math.sqrt(len(gap)):.4f} nats")
    xs = sample_2d(None, 5000, torch.Generator().manual_seed(3))
    print(f"[2D] exact score: MMD2 x1e4 {1e4 * mmd2(xs):.2f}")
    bins = np.digitize(sig.numpy(), [0.05, 1.0, 5.0])   # 0: sigma < 0.05, 2: 1 <= sigma < 5
    means = {}
    for mode in ["simple", "vlb_w", "vlb_is"]:
        rows = []
        for seed in seeds:
            net = train_eps(data, mode, seed=seed)
            b, exc, _, _ = bound_2d(net, y_test, torch.Generator().manual_seed(77))
            xs = sample_2d(net, 5000, torch.Generator().manual_seed(3))
            # errors E||eps_theta - eps*||^2 scaled by 1e3, as in Table 2
            rows.append([b - b_star, 1e3 * exc.numpy()[bins == 0].mean(), 1e3 * exc.numpy()[bins == 2].mean(), 1e4 * mmd2(xs)])
            print(f"[2D] {mode:>6} seed {seed}: excess bound {rows[-1][0]:.4f} | error x1e3 sigma<0.05 {rows[-1][1]:.1f} | "
                  f"error x1e3 1<sigma<5 {rows[-1][2]:.2f} | MMD2 x1e4 {rows[-1][3]:.2f}", flush=True)
        m = np.mean(rows, 0); se = np.std(rows, 0, ddof=1) / math.sqrt(len(rows)); means[mode] = m
        print(f"[2D] {mode:>6} MEAN of {len(rows)} seeds: excess bound {m[0]:.3f} | error x1e3 sigma<0.05 {m[1]:.1f} | "
              f"error x1e3 1<sigma<5 {m[2]:.2f} | MMD2 x1e4 {m[3]:.1f} +- {se[3]:.1f}")
    print(f"[2D] L_simple vs bound with t ~ w_t: {means['simple'][1] / means['vlb_is'][1]:.1f} times the error below sigma = 0.05, "
          f"{means['vlb_is'][2] / means['simple'][2]:.1f} times less error above sigma = 1")


if __name__ == "__main__":
    t0 = time.time()
    fig_weighting()
    sh, (t_lo, t_hi), t_one = shares()
    for (lo, hi), (b, s) in sh.items():
        print(f"share of the loss for sigma in [{lo}, {hi}): bound {b:.2f}, L_simple {s:.2f}")
    print(f"sigma in [0.3, 3] is DDPM steps t = {t_lo}..{t_hi}; sigma = 1 is t = {t_one}")
    Xtr, ytr, Xte, yte, net, clf, knn = digits_setup()
    kept = fig_class(net, clf, knn, Xte, yte)
    for s, (a, b) in zip(SIG_CLASS, kept):
        print(f"class kept after regeneration from sigma = {s:5.2f}: MLP {a:.2f}, 5-NN {b:.2f}")
    print(f"figures written to {FIGS} ({time.time() - t0:.0f}s)")
    if "numbers" in sys.argv[1:]:
        sub = Xtr[torch.randperm(1500, generator=torch.Generator().manual_seed(1))[:297]]
        to_bits = 1 / (64 * math.log(2))
        res = {}
        for name, sc in [("network", lambda x, s: net(x, s)), ("exact minimiser", lambda x, s: kde_score(x, Xtr, s))]:
            for split, X in [("train", sub), ("held-out", Xte)]:
                v, sg, per = bound_digits(sc, X); res[(name, split)] = (v, per)
                print(f"[digits] diffusion term of the bound, {name}, {split}: {v:.1f} nats/image = {v * to_bits:.3f} bits/dim")
        print(f"[digits] held-out bound, exact minimiser / network: factor {res[('exact minimiser', 'held-out')][0] / res[('network', 'held-out')][0]:.0f}")
        gap = res[("network", "held-out")][1] - res[("network", "train")][1]; ls = np.log(sg); m = sg <= 0.5
        print("[digits] network: held-out minus train, per sigma:",
              ", ".join(f"{s:.2f}: {x:.2f}" for s, x in zip(sg[::10], gap[::10])))
        print(f"[digits] network: share of its held-out minus train gap from sigma <= 0.5: "
              f"{trapezoid(gap[m], ls[m]) / trapezoid(gap, ls):.2f}")
        numbers_2d()
        print(f"total {time.time() - t0:.0f}s")
