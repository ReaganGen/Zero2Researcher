"""Generative-modelling toolkit for weeks 16-17 (Flow Matching, DDPM, classifier-free guidance).

This module holds the parts the course doesn't teach but can't do without: 2D toy distributions,
2D sample-quality metrics, time/parameterization conversions between Flow Matching and DDPM,
a small U-Net, MNIST tensors, and a small classifier for judging generated digits.

**What the course teaches is not here** (learners write it themselves): the Flow Matching
interpolation and velocity target, the training loop, Euler sampling, the DDPM ᾱ schedule and
ancestral sampling, and the classifier-free guidance combination formula.

The two conventions used throughout the course (week 16-17 lectures)::

    Flow Matching (MIT 6.S184 lecture notes):  x_t = t * x_data + (1 - t) * eps    t = 0 is noise, t = 1 is data
                                               velocity target velocity = x_data - eps
    DDPM (Ho, Jain & Abbeel 2020):             x   = sqrt(abar) * x_data + sqrt(1 - abar) * eps
                                               time 0 is data; the smaller abar (ᾱ), the more noise

The two conventions run time in opposite directions. The conversion functions in this module
always describe the DDPM-side noise level with ᾱ (``alpha_bar``), so they don't depend on any
particular β schedule; parameter names carry the convention as a suffix (``t_fm``, ``alpha_bar``)
so the two can't be mixed up by accident.

Data and metric functions take and return float32 torch tensors (metrics return Python floats).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import tr

__all__ = [
    "sample_moons", "sample_gaussian_mixture", "gaussian_mixture_means", "sample_checkerboard",
    "sample_spiral", "energy_distance", "knn_precision", "knn_recall",
    "fm_to_ddpm_time", "ddpm_to_fm_time", "fm_to_ddpm", "ddpm_to_fm", "convert_prediction",
    "SmallUNet", "count_parameters", "load_mnist", "downsample_mnist",
    "DigitClassifier", "train_mnist_classifier", "classifier_scores", "within_class_diversity",
]


# ---------------------------------------------------------------------------
# Randomness: rng can be None (torch's global RNG, controlled by torch.manual_seed),
# an integer seed, or a torch.Generator
# ---------------------------------------------------------------------------
def _generator(rng):
    if rng is None:
        return None
    if isinstance(rng, torch.Generator):
        return rng
    return torch.Generator().manual_seed(int(rng))


# ---------------------------------------------------------------------------
# 2D toy distributions (all sampled i.i.d., returned as (n, 2) float32 tensors)
# ---------------------------------------------------------------------------
def sample_moons(n, noise=0.05, scale=3.5, rng=None):
    """Two interleaving half-moons, **i.i.d.** version.

    Same shape as ``sklearn.datasets.make_moons`` (upper arc (cos θ, sin θ), lower arc
    (1 − cos θ, 0.5 − sin θ), plus isotropic Gaussian noise ``noise``), but each point picks an arc
    and an angle θ ~ U(0, π) **independently** at random. make_moons places points evenly along the
    arcs with ``np.linspace``, so two calls don't give i.i.d. samples, and the "real vs real" energy
    distance is consistently biased to about −0.004 (stage-6 research report §4.4); with this
    version the noise floor sits near 0.

    Finally the points are multiplied by ``scale`` and shifted to near the origin (3.5 by default,
    so the data scale is comparable to N(0, I) noise).
    """
    g = _generator(rng)
    upper = torch.rand(n, generator=g) < 0.5
    theta = torch.rand(n, generator=g) * math.pi
    x = torch.where(upper, torch.cos(theta), 1.0 - torch.cos(theta))
    y = torch.where(upper, torch.sin(theta), 0.5 - torch.sin(theta))
    pts = torch.stack([x, y], dim=1) + noise * torch.randn(n, 2, generator=g)
    return ((pts - torch.tensor([0.5, 0.25])) * scale).float()


def gaussian_mixture_means(k=2, radius=3.0):
    """Centers of the k components: evenly spaced on a circle of radius ``radius``, the j-th at angle 2πj/k. Returns a (k, 2) tensor."""
    angles = torch.arange(k, dtype=torch.float32) * (2 * math.pi / k)
    return radius * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)


def sample_gaussian_mixture(n, k=2, radius=3.0, std=0.7, rng=None, return_labels=False):
    """k equally weighted isotropic Gaussian components (centers from ``gaussian_mixture_means``); each point picks its component independently.

    Default k=2: centers (±3, 0), standard deviation 0.7 (the two-Gaussian set from the research
    report). Week 17 conditional generation uses ``k=3, radius=1.5, std=0.8`` (three deliberately
    overlapping Gaussians). With ``return_labels=True`` it also returns the component indices (n,).
    """
    g = _generator(rng)
    labels = torch.randint(0, k, (n,), generator=g)
    x = gaussian_mixture_means(k, radius)[labels] + std * torch.randn(n, 2, generator=g)
    return (x.float(), labels) if return_labels else x.float()


def sample_checkerboard(n, rng=None):
    """A checkerboard with 8 squares, on [−4, 4]².

    Adapted from ``checkerboard`` in FFJORD's ``lib/toy_data.py`` (rtqichen/ffjord, MIT License,
    Copyright (c) 2018 Ricky Tian Qi Chen and Will Grathwohl): numpy → torch, plus an rng argument.
    """
    g = _generator(rng)
    x1 = torch.rand(n, generator=g) * 4 - 2
    x2_ = torch.rand(n, generator=g) - torch.randint(0, 2, (n,), generator=g).float() * 2
    x2 = x2_ + torch.floor(x1) % 2
    return (torch.stack([x1, x2], dim=1) * 2).float()


def sample_spiral(n, noise=0.1, rng=None):
    """Two intertwined spiral arms (about 1.5 turns).

    Adapted from ``2spirals`` in FFJORD's ``lib/toy_data.py`` (MIT License, same copyright as above):
    numpy → torch. The original draws one arm from the first half of the points and the other arm
    from the second half; here each point picks its arm **independently** at random (so the samples
    are i.i.d.).
    """
    g = _generator(rng)
    r = torch.sqrt(torch.rand(n, generator=g)) * 540 * (2 * math.pi) / 360
    dx = -torch.cos(r) * r + torch.rand(n, generator=g) * 0.5
    dy = torch.sin(r) * r + torch.rand(n, generator=g) * 0.5
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    x = torch.stack([dx, dy], dim=1) * sign[:, None] / 3
    return (x + noise * torch.randn(n, 2, generator=g)).float()


# ---------------------------------------------------------------------------
# 2D sample-quality metrics
# ---------------------------------------------------------------------------
def _as_2d_float64(a):
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().to(torch.float64)
    else:
        a = torch.as_tensor(np.asarray(a, dtype=np.float64))
    return a.reshape(len(a), -1)


def _cdist(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


def energy_distance(x, y):
    """Energy distance between two sets of samples (Székely & Rizzo 2013), **squared form, U-statistic** estimate.

        E(X, Y) = 2·E‖X − Y‖ − E‖X − X'‖ − E‖Y − Y'‖

    In the population E ≥ 0, with E = 0 if and only if the two distributions are the same. Here
    both within-set terms drop the diagonal (each point's zero distance to itself) and divide by
    n(n − 1), which makes this an unbiased U-statistic. So when both sets come from the same
    distribution, the estimate fluctuates around 0 and **can be slightly negative** (with n = 2000
    the "real vs real" standard deviation is about 0.002–0.005 and depends on the data: over 150
    pairs of independent samples on our machine, about 0.002 for the spiral, about 0.003 for the
    moons and the checkerboard, and about 0.004–0.005 for the two Gaussians).

    Note: ``scipy.stats.energy_distance`` only supports 1D and returns the square root of the
    quantity above, so it isn't directly comparable. Energy distance is sensitive to overall
    position and scale but not to fine structure (for example a checkerboard collapsing into a
    blob), which is why the course also reports ``knn_precision``. The value depends on the data
    scale, so energy distances aren't comparable across datasets.

    x: (n, d), y: (m, d), tensors or arrays; returns a Python float.
    """
    x, y = _as_2d_float64(x), _as_2d_float64(y)
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        raise ValueError(tr("每组至少需要 2 个样本", "each set needs at least 2 samples"))
    dxy = _cdist(x, y).mean()
    dxx = _cdist(x, x).sum() / (n * (n - 1))
    dyy = _cdist(y, y).sum() / (m * (m - 1))
    return float(2 * dxy - dxx - dyy)


def _knn_radii(points, k, chunk=2048):
    radii = []
    for i in range(0, len(points), chunk):
        d = _cdist(points[i:i + chunk], points)
        radii.append(d.kthvalue(k + 1, dim=1).values)   # the smallest is the point itself (distance 0), so take the (k+1)-th smallest
    return torch.cat(radii)


def knn_precision(samples, reference, k=5):
    """k-NN precision (as defined in Kynkäänniemi et al. 2019, "Improved Precision and Recall Metric for
    Assessing Generative Models"): the fraction of generated samples that fall inside **some real sample's k-NN ball**.

    Each real point's ball radius is its distance to its k-th nearest other real point; the union
    of the balls approximates "where the real data lives". Precision measures how many generated
    points landed where the data should be (1 = none drawn in empty space). It ignores missed
    modes; ``knn_recall`` measures those. Range [0, 1], higher is better.

    Differences from the paper: the paper defaults to k = 3, computed in VGG-16 feature space with
    50,000 samples per set. This course works directly on 2D coordinates with about 2000 points per
    set and defaults to k = 5. With few points the k = 3 balls are thin, and even "real vs real"
    only reaches about 0.96–0.98; k = 5 brings it close to 1 (0.99–1.00 on our machine for the four
    2D datasets), so a "perfect score" is easier to read. A larger k means larger balls and higher
    precision, so only values computed with the same k are comparable.
    """
    samples, reference = _as_2d_float64(samples), _as_2d_float64(reference)
    radii = _knn_radii(reference, k)
    inside = []
    for i in range(0, len(samples), 2048):
        d = _cdist(samples[i:i + 2048], reference)
        inside.append((d <= radii[None, :]).any(dim=1))
    return float(torch.cat(inside).double().mean())


def knn_recall(samples, reference, k=5):
    """k-NN recall: the fraction of real samples that fall inside some **generated sample's** k-NN ball (measures missed modes).

    It is ``knn_precision`` with the two sets swapped. Range [0, 1], higher is better.
    """
    return knn_precision(reference, samples, k)


# ---------------------------------------------------------------------------
# Conversions between Flow Matching (t=0 is noise) and DDPM (time 0 is data)
# ---------------------------------------------------------------------------
def _t(v, like=None):
    if isinstance(v, torch.Tensor):
        return v
    dtype = like.dtype if isinstance(like, torch.Tensor) else torch.float32
    device = like.device if isinstance(like, torch.Tensor) else None
    return torch.as_tensor(v, dtype=dtype, device=device)


def fm_to_ddpm_time(t_fm):
    """FM time t (t=0 is noise) → the DDPM ᾱ with the same noise level.

    "Same noise level" means the same signal-to-noise ratio: the FM state t·x + (1−t)·ε has SNR
    t²/(1−t)², and the DDPM state has ᾱ/(1−ᾱ). Setting them equal gives ᾱ = t² / (t² + (1−t)²).
    Note that this is **not** simply 1 − t: the noise changes over time differently on the two paths.
    """
    t = _t(t_fm)
    return t ** 2 / (t ** 2 + (1 - t) ** 2)


def ddpm_to_fm_time(alpha_bar):
    """DDPM ᾱ → the FM time with the same SNR, t = √ᾱ / (√ᾱ + √(1−ᾱ)) (the inverse of ``fm_to_ddpm_time``)."""
    ab = _t(alpha_bar)
    a, s = ab.sqrt(), (1 - ab).sqrt()
    return a / (a + s)


def ddpm_to_fm(x_ddpm, alpha_bar):
    """DDPM state x = √ᾱ·x_data + √(1−ᾱ)·ε → the state of the same (x_data, ε) pair on the FM path.

    Returns (x_fm, t_fm), where x_fm = x_ddpm / (√ᾱ + √(1−ᾱ)) and t_fm = √ᾱ / (√ᾱ + √(1−ᾱ)).
    The two states differ only by a scale factor: the "recipe" ratio of data to noise is the same,
    so ε and x_data mean the same thing in both languages.
    alpha_bar can be a number or a tensor that broadcasts with x_ddpm (e.g. (B, 1) or (B, 1, 1, 1)).
    """
    ab = _t(alpha_bar, x_ddpm)
    a, s = ab.sqrt(), (1 - ab).sqrt()
    return x_ddpm / (a + s), a / (a + s)


def fm_to_ddpm(x_fm, t_fm):
    """FM state x = t·x_data + (1−t)·ε → DDPM state; returns (x_ddpm, alpha_bar). The inverse of ``ddpm_to_fm``."""
    t = _t(t_fm, x_fm)
    c = 1.0 / torch.sqrt(t ** 2 + (1 - t) ** 2)
    return c * x_fm, (c * t) ** 2


_PARAMS = {"fm": ("eps", "data", "velocity", "score"), "ddpm": ("eps", "data", "v", "score")}


def convert_prediction(pred, x_t, from_param, to_param, *, t_fm=None, alpha_bar=None):
    """Convert one kind of network prediction into another, at the same state x_t.

    Give **exactly one** time argument; it also tells which convention you mean:

    - ``t_fm=``: FM convention, x_t = t·data + (1−t)·ε. Parameterizations: ``"eps"`` (the noise ε),
      ``"data"`` (clean data), ``"velocity"`` (the FM velocity u = data − ε, what the week 16
      network outputs), and ``"score"``.
    - ``alpha_bar=``: DDPM convention, x_t = √ᾱ·data + √(1−ᾱ)·ε. Parameterizations: ``"eps"``,
      ``"data"``, ``"v"`` (the v-prediction of Salimans & Ho 2022: v = √ᾱ·ε − √(1−ᾱ)·data), and ``"score"``.

    ``"score"`` is an estimate of the score ∇log p_t(x_t) of x_t's distribution under that
    convention. Write the data coefficient as a and the noise coefficient as σ (FM: a = t,
    σ = 1 − t; DDPM: a = √ᾱ, σ = √(1−ᾱ)). Then score = −ε/σ; conversely ε = −σ·score and
    data = (x_t + σ²·score)/a (Tweedie's formula). So "predicting the noise" is (σ²-weighted)
    denoising score matching.

    The idea: any prediction together with x_t determines the pair (data, ε), and from that pair
    you can compute whichever parameterization you want.
    Watch out: (1) clean data is named "data", not "x0", because in the FM literature x0 often
    means the noise; (2) the v of v-prediction is **not** the FM velocity (it is a DDPM-convention
    quantity pointing from data to noise); (3) a third convention (e.g. the Google DeepMind blog
    post *Diffusion Meets Flow Matching*) defines the velocity as ε − x, exactly the negative of
    data − ε used here; (4) getting data from ε divides by t (or √ᾱ), which magnifies errors many
    times over at the pure-noise end; (5) the score depends on the convention: the same
    (data, ε) pair has the same ε in both conventions, but the scores differ by a factor.
    The FM state = DDPM state ÷ k (k = √ᾱ + √(1−ᾱ), see ``ddpm_to_fm``), so score_FM = k·score_DDPM.
    At the data end σ → 0, and getting the score from ε divides by σ, so it blows up.
    """
    if (t_fm is None) == (alpha_bar is None):
        raise ValueError(tr("恰好给一个时间参数：t_fm=（FM 约定，t=0 噪声）或 alpha_bar=（DDPM 约定）",
                            "give exactly one time argument: t_fm= (FM convention, t=0 is noise) "
                            "or alpha_bar= (DDPM convention)"))
    conv = "fm" if t_fm is not None else "ddpm"
    for p in (from_param, to_param):
        if p not in _PARAMS[conv]:
            raise ValueError(tr(f"{conv.upper()} 约定下的参数化只有 {_PARAMS[conv]}，收到 {p!r}",
                                f"the {conv.upper()} convention only has the parameterizations "
                                f"{_PARAMS[conv]}; got {p!r}")
                             + (tr("（FM 速度请用 t_fm=）", " (for the FM velocity, use t_fm=)")
                                if p == "velocity" else "")
                             + (tr("（v-prediction 请用 alpha_bar=）", " (for v-prediction, use alpha_bar=)")
                                if p == "v" else ""))
    if conv == "fm":
        a = _t(t_fm, x_t)
        s = 1 - a
    else:
        ab = _t(alpha_bar, x_t)
        a, s = ab.sqrt(), (1 - ab).sqrt()
    if from_param == "eps":
        eps = pred
        data = (x_t - s * eps) / a
    elif from_param == "data":
        data = pred
        eps = (x_t - a * data) / s
    elif from_param == "velocity":          # u = data − ε, and a + s = 1
        data = x_t + s * pred
        eps = x_t - a * pred
    elif from_param == "score":             # score = −ε/s (s is the noise coefficient); data is Tweedie's (x_t + s²·score)/a
        eps = -s * pred
        data = (x_t + s ** 2 * pred) / a
    else:                                   # "v" = a·ε − s·data, and a² + s² = 1
        data = a * x_t - s * pred
        eps = s * x_t + a * pred
    if to_param == "eps":
        return eps
    if to_param == "data":
        return data
    if to_param == "velocity":
        return data - eps
    if to_param == "score":
        return -eps / s
    return a * eps - s * data


# ---------------------------------------------------------------------------
# Small U-Net (adapted from MNISTUNet in MIT 6.S184 2025 Lab 3)
# ---------------------------------------------------------------------------
class _FourierEncoder(nn.Module):
    """Random-Fourier-feature time encoding (unchanged from MIT Lab 3; itself based on lucidrains/denoising-diffusion-pytorch, MIT)."""

    def __init__(self, dim):
        super().__init__()
        assert dim % 2 == 0
        self.weights = nn.Parameter(torch.randn(1, dim // 2))

    def forward(self, t):
        freqs = t.view(-1, 1) * self.weights * 2 * math.pi
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1) * math.sqrt(2)


def _norm(c):
    return nn.GroupNorm(min(8, c), c)


class _ResidualLayer(nn.Module):
    def __init__(self, channels, t_dim, y_dim):
        super().__init__()
        self.block1 = nn.Sequential(nn.SiLU(), _norm(channels), nn.Conv2d(channels, channels, 3, padding=1))
        self.block2 = nn.Sequential(nn.SiLU(), _norm(channels), nn.Conv2d(channels, channels, 3, padding=1))
        self.time_adapter = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, channels))
        self.y_adapter = (nn.Sequential(nn.Linear(y_dim, y_dim), nn.SiLU(), nn.Linear(y_dim, channels))
                          if y_dim else None)

    def forward(self, x, t_embed, y_embed):
        h = self.block1(x) + self.time_adapter(t_embed)[:, :, None, None]
        if self.y_adapter is not None:
            h = h + self.y_adapter(y_embed)[:, :, None, None]
        return x + self.block2(h)


class SmallUNet(nn.Module):
    """A small U-Net: ``model(x, t)`` or ``model(x, t, y)`` → a tensor with the same shape as x.

    The course uses it as a black box; you only need to understand its inputs and outputs:

    - ``x``: images of shape (B, in_ch, img_size, img_size) (in the course, MNIST scaled to [−1, 1]);
    - ``t``: one time per image, with shape (B,), (B, 1), (B, 1, 1, 1), or a single number (flattened
      to (B,) internally); **what the time means depends on how you train**: t_fm (0 = noise) in FM,
      DDPM time (0 = data) in DDPM;
    - ``y``: class labels (B,), integers 0…num_classes−1; **the null (unconditional) class is
      num_classes**, i.e. ``model.null_class``. Only needed (and only accepted) when
      ``num_classes`` is not None.
    - What the output means also depends on training: FM training gives a velocity, DDPM training
      gives the noise ε.

    Architecture: initial conv → per level, ``n_res`` residual layers + a stride-2 conv to
    downsample → middle residual layers → bilinear upsampling + conv + additive skip → residual
    layers → output conv. Time (and class) embeddings go through a small MLP and are added to the
    channels of every residual layer. Channel counts are ``channels[i] = base_ch · 2^i`` over
    ``levels`` levels (by default two levels at 14×14 and three at 28×28); ``img_size`` must be
    divisible by 2^(levels−1). Parameter counts:

    =====================================================  ===========
    Configuration                                          Parameters
    =====================================================  ===========
    ``SmallUNet(img_size=14)`` (base 32, 2 levels, n_res 1)  ~160,000
    same + ``num_classes=10``                              ~170,000
    ``SmallUNet(img_size=28, n_res=1)`` (3 levels)           ~690,000
    ``SmallUNet(img_size=28, n_res=2)`` (unconditional)      ~1.19 million
    same + ``num_classes=10`` (= MIT's configuration)      ~1.23 million
    =====================================================  ===========

    MIT's original ``MNISTUNet([32, 64, 128], 2, 40, 40)`` has a class embedding, and its parameter
    tensors match those of ``SmallUNet(img_size=28, n_res=2, num_classes=10)`` shape for shape
    (1,233,325 parameters); 1.19 million is the count without the class branch.

    Source and changes: adapted from ``MNISTUNet`` in MIT 6.S184 (IAP 2025) Lab 3
    (https://github.com/eje24/iap-diffusion-labs , branch ``2025``; MIT License,
    Copyright (c) 2025 Ezra Erives and Peter Holderrieth; full license text at the end of this file).
    Changes: (1) BatchNorm → GroupNorm (so statistics don't drift with time t in eval mode);
    (2) works on 28×28 or 14×14 directly instead of first upscaling to 32×32; (3) channel counts
    are generated from ``base_ch``/``levels``; (4) the class embedding is optional, and with
    ``num_classes=None`` the whole class branch is not built; (5) the time input accepts several
    shapes; (6) no attention layers (the original has none either).
    The Fourier time encoding and the residual-layer structure are unchanged.
    """

    def __init__(self, in_ch=1, base_ch=32, levels=None, n_res=1, num_classes=None, img_size=14,
                 t_embed_dim=40, y_embed_dim=40, channels=None):
        super().__init__()
        if channels is None:
            if levels is None:
                levels = 2 if img_size <= 16 else 3
            channels = [base_ch * 2 ** i for i in range(levels)]
        channels = list(channels)
        if img_size % (2 ** (len(channels) - 1)) != 0:
            raise ValueError(tr(f"img_size={img_size} 不能被 2^{len(channels) - 1} 整除："
                                f"{len(channels)} 级 U-Net 要下采样 {len(channels) - 1} 次",
                                f"img_size={img_size} is not divisible by 2^{len(channels) - 1}: "
                                f"a {len(channels)}-level U-Net downsamples {len(channels) - 1} time(s)"))
        self.img_size, self.in_ch, self.channels = img_size, in_ch, channels
        self.num_classes = num_classes
        self.null_class = num_classes
        y_dim = y_embed_dim if num_classes is not None else 0
        self.init_conv = nn.Sequential(nn.Conv2d(in_ch, channels[0], 3, padding=1), _norm(channels[0]), nn.SiLU())
        self.time_embedder = _FourierEncoder(t_embed_dim)
        self.y_embedder = nn.Embedding(num_classes + 1, y_dim) if num_classes is not None else None
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            self.encoders.append(nn.ModuleList([_ResidualLayer(c_in, t_embed_dim, y_dim) for _ in range(n_res)]))
            self.downs.append(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1))
        self.mid = nn.ModuleList([_ResidualLayer(channels[-1], t_embed_dim, y_dim) for _ in range(n_res)])
        for c_in, c_out in reversed(list(zip(channels[:-1], channels[1:]))):
            self.ups.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"),
                                          nn.Conv2d(c_out, c_in, 3, padding=1)))
            self.decoders.append(nn.ModuleList([_ResidualLayer(c_in, t_embed_dim, y_dim) for _ in range(n_res)]))
        self.final_conv = nn.Conv2d(channels[0], in_ch, 3, padding=1)

    def forward(self, x, t, y=None):
        B = x.shape[0]
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1)
        if t.numel() == 1:
            t = t.expand(B)                     # a single number: every image shares the same time (common when sampling)
        elif t.numel() != B:
            raise ValueError(tr(f"时间 t 应是一个数或每张图一个（共 {B} 个），实际有 {t.numel()} 个",
                                f"time t should be a single number or one per image ({B} in all), "
                                f"but it has {t.numel()}"))
        t_embed = self.time_embedder(t)
        if self.y_embedder is None:
            if y is not None:
                raise ValueError(tr("这是无条件模型（num_classes=None），不接受类别标签 y",
                                    "this is an unconditional model (num_classes=None); it doesn't take class labels y"))
            y_embed = None
        else:
            if y is None:
                raise ValueError(tr(f"条件模型需要类别标签 y；无条件预测请传 null 类别 {self.null_class}",
                                    f"a conditional model needs class labels y; for an unconditional "
                                    f"prediction, pass the null class {self.null_class}"))
            y_embed = self.y_embedder(torch.as_tensor(y, device=x.device).long().reshape(B))
        h = self.init_conv(x)
        skips = []
        for blocks, down in zip(self.encoders, self.downs):
            for block in blocks:
                h = block(h, t_embed, y_embed)
            h = down(h)
            skips.append(h)
        for block in self.mid:
            h = block(h, t_embed, y_embed)
        for up, blocks in zip(self.ups, self.decoders):
            h = up(h + skips.pop())
            for block in blocks:
                h = block(h, t_embed, y_embed)
        return self.final_conv(h)


def count_parameters(model):
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# MNIST tensors
# ---------------------------------------------------------------------------
def downsample_mnist(x, size=14):
    """Shrink 28×28 images to size×size with average pooling (size must divide 28; the course uses 14).

    Accepts (N, 28, 28) or (N, C, 28, 28) and returns (N, C, size, size). On a CPU, 14×14 is the
    practical limit for "training decent-looking digits in a few minutes" (stage-6 research report §5.6).
    """
    x = torch.as_tensor(x).float()
    if x.dim() == 3:
        x = x[:, None]
    if x.shape[-1] % size != 0:
        raise ValueError(tr(f"size={size} 必须整除原图边长 {x.shape[-1]}",
                            f"size={size} must divide the original image side {x.shape[-1]}"))
    k = x.shape[-1] // size
    return F.avg_pool2d(x, k) if k > 1 else x


def load_mnist(size=14, train=True, n=None, seed=0):
    """MNIST images and labels, scaled to [−1, 1] (the generative-modelling convention: background −1, strokes +1).

    Returns (x, y): x is (N, 1, size, size) float32 and y is (N,) int64. If ``n`` is not None, draws
    n images at random, fixed by ``seed``. The first call downloads to ``data.download_root()``
    (about 11MB, shared across weeks).
    """
    from torchvision import datasets
    from . import data

    for attempt in (1, 2):
        try:
            ds = datasets.MNIST(root=data.download_root(), train=train, download=True)
            break
        except Exception as e:  # noqa: BLE001  retry once in case of a network hiccup
            if attempt == 2:
                raise
            print(tr("MNIST 下载失败，重试一次：", "MNIST download failed, retrying once:"), e)
    x, y = ds.data, ds.targets.clone()
    if n is not None and n < len(x):
        idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]
        x, y = x[idx], y[idx]
    x = downsample_mnist(x.float() / 255.0, size) if size != 28 else x.float()[:, None] / 255.0
    return x * 2 - 1, y


# ---------------------------------------------------------------------------
# A small classifier for judging generated digits (the week 10 SmallCNN architecture)
# ---------------------------------------------------------------------------
class DigitClassifier(nn.Module):
    """Two 3×3 conv layers (1→32→64, each followed by ReLU and 2×2 max pooling) + one fully connected layer; input is MNIST in [−1, 1]."""

    def __init__(self, img_size=14):
        super().__init__()
        side = img_size // 2 // 2
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * side * side, 10))
        self.img_size = img_size

    def forward(self, x):
        return self.net(x)


def train_mnist_classifier(size=14, epochs=1, seed=0, device="cpu", verbose=True):
    """Train a ``DigitClassifier`` on the full MNIST training set (60,000 images, scaled to [−1, 1]) and return the model in eval mode.

    Default: 14×14, 1 epoch, Adam 1e-3, batch 128; a dozen or so seconds on a CPU, test accuracy
    about 0.98. The test accuracy is stored in ``model.test_accuracy``. Week 17 uses it to judge
    "which digit was this generated image recognized as".

    **Warning**: the classifier has only seen real digits, and it gives high confidence even to
    inputs that look like nothing at all: pure Gaussian noise gets classified into one and the same
    class with very high confidence. So its verdicts must be reported together with a negative
    control and the class entropy (see ``classifier_scores``).
    """
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    x, y = load_mnist(size=size, train=True)
    xt, yt = load_mnist(size=size, train=False)
    model = DigitClassifier(size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 128):
            b = perm[i:i + 128]
            loss = F.cross_entropy(model(x[b].to(device)), y[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(xt[i:i + 2000].to(device)).argmax(1).cpu() for i in range(0, len(xt), 2000)])
    model.test_accuracy = float((pred == yt).float().mean())
    if verbose:
        print(tr(f"判定用分类器（{size}×{size}）测试准确率 {model.test_accuracy:.4f}",
                 f"Judging classifier ({size}×{size}) test accuracy {model.test_accuracy:.4f}"))
    return model


@torch.no_grad()
def classifier_scores(clf, x, targets=None):
    """Score a batch of images with the classifier. Returns a dict:

    - ``frac_target``: the fraction classified as the target class (only if ``targets`` is given);
    - ``mean_confidence``: the mean of the top softmax probability; ``frac_confident``: the fraction
      whose top probability is > 0.9;
    - ``class_entropy``: the normalized entropy H/ln 10 ∈ [0, 1] of the **histogram of predicted
      classes**: 1 means all 10 classes are predicted equally often, 0 means everything goes to
      one class (which is what pure noise does);
    - ``pred_counts``: how many times each of the 10 classes was predicted.

    Images are first clipped to [−1, 1] (the only range the classifier has seen). High confidence
    does **not** mean the samples are good: look at the negative control first.
    """
    clf.eval()
    dev = next(clf.parameters()).device
    x = torch.as_tensor(x).float().clamp(-1, 1)
    probs = torch.cat([F.softmax(clf(x[i:i + 1000].to(dev)), dim=1).cpu() for i in range(0, len(x), 1000)])
    conf, pred = probs.max(dim=1)
    counts = torch.bincount(pred, minlength=10).double()
    p = counts / counts.sum()
    ent = float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(10))
    out = {"mean_confidence": float(conf.mean()), "frac_confident": float((conf > 0.9).float().mean()),
           "class_entropy": ent, "pred_counts": [int(c) for c in counts]}
    if targets is not None:
        out["frac_target"] = float((pred == torch.as_tensor(targets).cpu()).float().mean())
    return out


@torch.no_grad()
def within_class_diversity(x, labels):
    """Mean pairwise pixel L2 distance between samples of the same class (averaged within each class, then over classes). Larger means more diverse."""
    x = torch.as_tensor(x).float().reshape(len(x), -1).cpu()
    labels = torch.as_tensor(labels).cpu()
    per_class = [torch.pdist(x[labels == c]).mean() for c in labels.unique() if int((labels == c).sum()) > 1]
    return float(torch.stack(per_class).mean())


# ---------------------------------------------------------------------------
# Third-party notices
#
# SmallUNet (and its helper classes above) is adapted from MNISTUNet in
# https://github.com/eje24/iap-diffusion-labs (branch 2025, labs/lab_three.ipynb):
#     Copyright (c) 2025 Ezra Erives and Peter Holderrieth
# sample_checkerboard and sample_spiral are adapted from lib/toy_data.py in
# https://github.com/rtqichen/ffjord:
#     Copyright (c) 2018 Ricky Tian Qi Chen and Will Grathwohl
# Both are distributed under the MIT License:
#
#     Permission is hereby granted, free of charge, to any person obtaining a copy
#     of this software and associated documentation files (the "Software"), to deal
#     in the Software without restriction, including without limitation the rights
#     to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#     copies of the Software, and to permit persons to whom the Software is
#     furnished to do so, subject to the following conditions:
#
#     The above copyright notice and this permission notice shall be included in all
#     copies or substantial portions of the Software.
#
#     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#     IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#     FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#     AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#     LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#     OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#     SOFTWARE.
# ---------------------------------------------------------------------------
