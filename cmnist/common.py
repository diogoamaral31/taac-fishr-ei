"""Código comum do Colored MNIST da fase final (Pessoa B).

Um único gerador de dados, o MLP do IRM e o Fishr com gradientes por exemplo
em forma fechada. Todas as divisões (true, random, erm_errors, eiil, fishr_ei)
treinam sobre exatamente os mesmos dados para cada par (ruído, seed), por isso
as comparações por seed são emparelhadas.

Protocolo de dados: o do script oficial do Fishr
(external/fishr/coloredmnist/train_coloredmnist.py, que vem do IRM):
  * 50 000 primeiras imagens do MNIST de treino, baralhadas; metades pares e
    ímpares formam os ambientes de treino com ruído de cor 0.2 e 0.1;
  * as 10 000 restantes formam o teste, com ruído de cor 0.9;
  * imagens 14x14 com 2 canais, etiqueta = dígito < 5, trocada com
    probabilidade `noise` (label_flipping_prob).
Única diferença: 10% de cada ambiente de treino fica de fora como validação
(`is_val`). Serve só para escolher os hiperparâmetros da inferência; o Fishr
treina nos outros 90%.

Hiperparâmetros do Fishr: os do artigo (iguais ao repo oficial).
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cmnist"
RESULTS_DIR = ROOT / "results" / "cmnist"
RAW_CSV = ROOT / "results" / "raw" / "cmnist.csv"

NOISES = (0.05, 0.10, 0.25)          # obrigatório no plano da fase final
EXTRA_NOISES = (0.15, 0.20)          # "se sobrar tempo"
GRID_SEEDS = tuple(range(10))        # 10 seeds por célula
SELECTION_SEEDS = (100, 101, 102)    # seeds só para escolher hiperparâmetros
SPLITS = ("true", "random", "erm_errors", "eiil", "fishr_ei")
VAL_FRACTION = 0.10
MIN_GROUP_FRACTION = 0.05            # abaixo disto a divisão conta como colapsada

# Hiperparâmetros do artigo do Fishr (Colored MNIST, setup do IRM).
FISHR_HP = dict(
    hidden_dim=390,
    l2_regularizer_weight=0.00110794568,
    lr=0.0004898536566546834,
    penalty_anneal_iters=190,
    penalty_weight=91257.18613115903,
    steps=501,
)


def setting_name(noise):
    """setting no formato comum do grupo: o ruído como número simples (0.05, 0.1, 0.25)."""
    return "%g" % float(noise)


def parse_setting(setting):
    """Ruído a partir do setting; aceita também o formato antigo "noise=0.05"."""
    return float(str(setting).split("=")[-1])


def ref_path(noise, seed):
    return DATA_DIR / ("ref_%.2f_%d.npz" % (noise, seed))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
_MNIST_CACHE = {}


def load_mnist(root=None):
    """MNIST de treino (60 000 imagens) como tensores uint8/int64 em CPU."""
    root = os.path.expanduser(root or os.environ.get("MNIST_ROOT", "~/datasets/mnist"))
    if root not in _MNIST_CACHE:
        from torchvision import datasets
        mnist = datasets.MNIST(root, train=True, download=True)
        _MNIST_CACHE[root] = (mnist.data.clone(), mnist.targets.clone())
    return _MNIST_CACHE[root]


def _make_environment(images, digits, color_noise, label_noise, generator):
    """Igual ao make_environment do IRM/Fishr, mas com um gerador explícito."""
    images = images.reshape((-1, 28, 28))[:, ::2, ::2]
    n = len(digits)
    digit_lt5 = (digits < 5).float()
    flip_label = (torch.rand(n, generator=generator) < label_noise).float()
    labels = (digit_lt5 - flip_label).abs()
    flip_color = (torch.rand(n, generator=generator) < color_noise).float()
    colors = (labels - flip_color).abs()
    images = torch.stack([images, images], dim=1).clone()
    images[torch.arange(n), (1 - colors).long(), :, :] *= 0
    return {
        "x": images.float() / 255.0,
        "y": labels,
        "color": colors,
        "digit_lt5": digit_lt5,
    }


def make_data(noise, seed, mnist_root=None, device="cpu"):
    """Dados do Colored MNIST para um par (ruído, seed). Determinístico.

    A mesma seed dá a mesma ordem de imagens e os mesmos números aleatórios em
    todos os níveis de ruído (as trocas de etiqueta ficam encaixadas: o que é
    trocado a 0.05 também o é a 0.10).

    Devolve dict com:
      train: x (n,2,14,14), y, color, digit_lt5, true_env (0/1), group, is_val
      test:  x, y, color, digit_lt5
    group = 1 se a cor concorda com a etiqueta (final, com ruído), 0 se não.
    """
    data, targets = load_mnist(mnist_root)
    generator = torch.Generator().manual_seed(int(seed))
    perm = torch.from_numpy(np.random.RandomState(int(seed)).permutation(50000))
    train_images, train_digits = data[:50000][perm], targets[:50000][perm]

    parts = []
    for env_id, (sl, color_noise) in enumerate(((slice(0, None, 2), 0.2),
                                                (slice(1, None, 2), 0.1))):
        env = _make_environment(train_images[sl], train_digits[sl],
                                color_noise, noise, generator)
        n_env = len(env["y"])
        env["true_env"] = torch.full((n_env,), float(env_id))
        is_val = torch.zeros(n_env, dtype=torch.bool)
        is_val[n_env - int(round(VAL_FRACTION * n_env)):] = True  # ordem já é aleatória
        env["is_val"] = is_val
        parts.append(env)
    train = {key: torch.cat([parts[0][key], parts[1][key]]) for key in parts[0]}
    train["group"] = (train["color"] == train["y"]).float()

    test = _make_environment(data[50000:], targets[50000:], 0.9, noise, generator)
    for split in (train, test):
        for key in split:
            split[key] = split[key].to(device)
    return {"train": train, "test": test}


def swap_colors(x):
    """Contrafactual de cor: troca os dois canais."""
    return x.flip(1)


# --------------------------------------------------------------------------- #
# Modelo e treino
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    """MLP do IRM/Fishr. Devolve (features da penúltima camada, logits)."""

    def __init__(self, hidden_dim=FISHR_HP["hidden_dim"]):
        super().__init__()
        lin1 = nn.Linear(2 * 14 * 14, hidden_dim)
        lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)
        for lin in (lin1, lin2, self.classifier):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.main = nn.Sequential(lin1, nn.ReLU(True), lin2, nn.ReLU(True))

    def forward(self, x):
        features = self.main(x.reshape(x.shape[0], 2 * 14 * 14))
        return features, self.classifier(features).squeeze(-1)


def per_example_last_layer_grads(features, logits, y):
    """Gradiente da BCE por exemplo na última camada: (p - y) * [z, 1].

    É exatamente o que o BackPACK BatchGrad devolve multiplicado pelo tamanho
    do batch (como no script oficial). Diferenciável (create_graph implícito).
    """
    residual = (torch.sigmoid(logits) - y).unsqueeze(1)
    return torch.cat([residual * features, residual], dim=1)


def grads_variance(features, logits, y):
    grads = per_example_last_layer_grads(features, logits, y)
    grads = grads - grads.mean(dim=0, keepdim=True)
    return grads.pow(2).mean(dim=0)


def fishr_penalty(variances):
    mean_var = torch.stack(variances).mean(dim=0)
    return sum((v - mean_var).pow(2).sum() for v in variances)


def accuracy(logits, y):
    return ((logits > 0).float() == y).float().mean().item()


def train_fishr(x, y, env, test_x, test_y, seed, hp=None, use_penalty=True,
                verbose=False):
    """Treina o MLP com Fishr sobre a divisão `env` (tensor 0/1 com len(x)).

    Segue o ciclo de treino do script oficial (batch completo, Adam, L2,
    annealing do peso da penalização, reescala da perda). Com
    `use_penalty=False` é o ERM com o mesmo calendário.
    Se um dos grupos estiver vazio treina só com o outro (penalização 0).

    Devolve (modelo, métricas). train_acc é a exatidão sobre todos os
    exemplos de treino juntos (igual para todas as divisões).
    """
    hp = dict(FISHR_HP, **(hp or {}))
    set_seed(seed)
    model = MLP(hp["hidden_dim"]).to(x.device)
    optimizer = optim.Adam(model.parameters(), lr=hp["lr"])
    env = env.to(x.device)
    env_idx = [torch.nonzero(env == e, as_tuple=True)[0] for e in (0, 1)]
    env_data = [(x[idx], y[idx]) for idx in env_idx if idx.numel() > 0]

    for step in range(hp["steps"]):
        nlls, variances = [], []
        for env_x, env_y in env_data:
            features, logits = model(env_x)
            nlls.append(nn.functional.binary_cross_entropy_with_logits(logits, env_y))
            if use_penalty:
                variances.append(grads_variance(features, logits, env_y))
        loss = torch.stack(nlls).mean()
        weight_norm = sum(w.norm().pow(2) for w in model.parameters())
        loss = loss + hp["l2_regularizer_weight"] * weight_norm
        if use_penalty and len(variances) == 2:
            penalty = fishr_penalty(variances)
            weight = hp["penalty_weight"] if step >= hp["penalty_anneal_iters"] else 1.0
            loss = loss + weight * penalty
            if weight > 1.0:
                loss = loss / weight
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if verbose and step % 100 == 0:
            with torch.no_grad():
                print("step %4d  loss %.5f  train %.4f  test %.4f" % (
                    step, loss.item(), accuracy(model(x)[1], y),
                    accuracy(model(test_x)[1], test_y)), flush=True)

    with torch.no_grad():
        metrics = {
            "train_acc": accuracy(model(x)[1], y),
            "test_acc": accuracy(model(test_x)[1], test_y),
        }
    return model, metrics


@torch.no_grad()
def predict(model, x, batch_size=20000):
    feats, logits = [], []
    for start in range(0, len(x), batch_size):
        f, l = model(x[start:start + batch_size])
        feats.append(f)
        logits.append(l)
    return torch.cat(feats), torch.cat(logits)
