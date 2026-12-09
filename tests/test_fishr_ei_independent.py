"""Testes independentes de shared/fishr_ei.py.

Não reutiliza helpers dos testes do autor. Implementa a matemática da especificação
de raiz (h~, D(q), força bruta) e compara com o código.
Correr: python -m pytest tests -q   (os testes de escala demoram ~10-20 s)
"""
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import shared.fishr_ei as fe  # noqa: E402

RESULTS = {}  # números impressos com -s


# --------------------------------------------------------------------------- #
# implementação de referência (a partir da especificação)
def ref_h_tilde(g):
    g = np.asarray(g, dtype=np.float64)
    n, d = g.shape
    gbar = np.zeros(d)
    for i in range(n):
        gbar += g[i]
    gbar /= n
    h = np.empty_like(g)
    for i in range(n):
        h[i] = (g[i] - gbar) ** 2
    hbar = h.sum(axis=0) / n
    return h - hbar


def ref_D(ht, q):
    """Forma da especificação ANTES de simplificar: (1/N) sum q h~ - (1/N) sum (1-q) h~."""
    q = np.asarray(q, dtype=np.float64)
    n = ht.shape[0]
    return (q @ ht) / n - ((1 - q) @ ht) / n


def brute_force(ht):
    n = ht.shape[0]
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
    D = (2.0 / n) * (masks @ ht)
    vals = np.einsum("ij,ij->i", D, D)
    return vals.max(), masks[vals.argmax()]


def logistic_fit(X, y, l2=1e-4, iters=50):
    """Newton para regressão logística com viés (sem sklearn)."""
    Xb = np.column_stack([X, np.ones(len(X))])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        grad = Xb.T @ (p - y) / len(y) + l2 * w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb / len(y) + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, grad)
    p = 1 / (1 + np.exp(-Xb @ w))
    return w, p, Xb


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# --------------------------------------------------------------------------- #
# 1. derivação
def test_h_tilde_matches_spec_and_centering_over_all_N():
    rng = np.random.default_rng(0)
    g = rng.standard_normal((300, 6)) + 5.0  # média longe de 0: apanha centragem errada
    ht = fe.centered_contributions(g)
    np.testing.assert_allclose(ht, ref_h_tilde(g), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ht.sum(axis=0), 0, atol=1e-9)
    # float32 de entrada é promovido a float64
    assert fe.centered_contributions(g.astype(np.float32)).dtype == np.float64


def test_D_formula_and_identity():
    rng = np.random.default_rng(1)
    g = rng.standard_t(3, (400, 5))
    ht = ref_h_tilde(g)
    for _ in range(20):
        q = (rng.random(400) < rng.random()).astype(float)
        D = ref_D(ht, q)
        np.testing.assert_allclose(D, (2 / 400) * (q @ ht), atol=1e-12)
        assert fe.fishr_ei_objective(ht, q) == pytest.approx(D @ D, rel=1e-10, abs=1e-300)
        # identidade: D = 2 pi_A pi_B (m_A - m_B), m = média de h no grupo
        if 0 < q.sum() < 400:
            h = (g - g.mean(0)) ** 2
            pa = q.mean()
            ident = 2 * pa * (1 - pa) * (h[q == 1].mean(0) - h[q == 0].mean(0))
            np.testing.assert_allclose(D, ident, atol=1e-10)
    assert fe.fishr_ei_objective(ht, np.ones(400)) < 1e-25
    assert fe.fishr_ei_objective(ht, np.zeros(400)) == 0.0


def test_convex_in_soft_q():
    rng = np.random.default_rng(2)
    ht = ref_h_tilde(rng.standard_normal((50, 4)))
    f = lambda q: fe.fishr_ei_objective(ht, q)  # noqa: E731
    for _ in range(200):
        q1, q2, lam = rng.random(50), rng.random(50), rng.random()
        assert f(lam * q1 + (1 - lam) * q2) <= lam * f(q1) + (1 - lam) * f(q2) + 1e-14


def test_alternation_step_is_monotone_ascent():
    rng = np.random.default_rng(3)
    for trial in range(30):
        ht = ref_h_tilde(rng.standard_t(2, (200, 6)))
        a = rng.random(200) > 0.5
        prev = fe.fishr_ei_objective(ht, a)
        for _ in range(20):
            a_new, obj, _, conv = fe._ascent(ht, a, 1)
            assert obj >= prev * (1 - 1e-12)
            # o passo é o do enunciado: A' = {i : u.h~_i > 0}, u = soma em A
            if not conv:
                np.testing.assert_array_equal(a_new, (ht @ ht[a].sum(0)) > 0)
            prev, a = obj, a_new
            if conv:
                break


# --------------------------------------------------------------------------- #
# (a) ótimo global por força bruta
def test_bruteforce_global_optimum():
    rng = np.random.default_rng(10)
    n_cases, hits, worst = 0, 0, 1.0
    for case in range(240):
        n, d = int(rng.integers(4, 15)), int(rng.integers(1, 8))
        kind = case % 3
        if kind == 0:
            g = rng.standard_normal((n, d))
        elif kind == 1:
            g = rng.standard_t(2, (n, d))
        else:  # gradientes de logística: (p - y)[z, 1]
            z = rng.standard_normal((n, d - 1))
            y = rng.integers(0, 2, n)
            p = rng.random(n)
            g = (p - y)[:, None] * np.column_stack([z, np.ones(n)])
        ht = ref_h_tilde(g)
        opt, _ = brute_force(ht)
        _, split, info = quiet(fe.infer_envs, g, None, n_steps=100, seed=case, return_info=True)
        found = fe.fishr_ei_objective(ht, split)
        assert info["objective"] == pytest.approx(found, rel=1e-9, abs=1e-300)
        assert found <= opt * (1 + 1e-9)
        ratio = found / opt if opt > 0 else 1.0
        worst = min(worst, ratio)
        hits += ratio > 1 - 1e-9
        n_cases += 1
    RESULTS["bruteforce"] = (hits, n_cases, worst)
    print("\n[força bruta] ótimo global em %d/%d casos; pior razão %.4f" % (hits, n_cases, worst))
    assert hits / n_cases >= 0.95
    assert worst > 0.9


# --------------------------------------------------------------------------- #
# (b) mesma média, variâncias diferentes
@pytest.mark.parametrize("frac,d,scale,min_pur", [(0.1, 10, 3.0, 0.9), (0.3, 20, 2.0, 0.95),
                                                  (0.5, 5, 2.0, 0.75), (0.3, 1, 3.0, 0.75),
                                                  (0.2, 50, 1.7, 0.9)])
def test_equal_mean_different_variance(frac, d, scale, min_pur):
    """Mesma média, variâncias diferentes. A pureza tem um teto intrínseco quando as
    distribuições se sobrepõem (d pequeno, razão de escalas pequena), por isso o critério
    principal é: a procura chega a um objetivo >= ao da divisão verdadeira."""
    rng = np.random.default_rng(int(100 * frac) + d)
    n = 4000
    na = int(frac * n)
    g = rng.standard_normal((n, d))
    g[:na] *= scale
    truth = np.r_[np.ones(na), np.zeros(n - na)].astype(np.int8)
    perm = rng.permutation(n)
    g, truth = g[perm], truth[perm]
    _, split = quiet(fe.infer_envs, g, None, n_steps=100, seed=0)
    ht = ref_h_tilde(g)
    obj_found, obj_true = fe.fishr_ei_objective(ht, split), fe.fishr_ei_objective(ht, truth)
    pur = fe.partition_purity(split, truth)
    RESULTS.setdefault("variance_groups", []).append((frac, d, scale, pur, obj_found / obj_true))
    print("\n[variâncias] frac=%.1f d=%d escala=%.1f pureza=%.3f obj_encontrado/obj_verdadeiro=%.3f"
          % (frac, d, scale, pur, obj_found / obj_true))
    assert obj_found >= obj_true * (1 - 1e-9)
    assert pur > min_pur
    if d == 1:  # com d = 1 o ótimo global é exatamente {h~ > 0} (ou o complemento)
        exact = (ht[:, 0] > 0).astype(np.int8)
        assert fe.partition_purity(split, exact) == 1.0


# (c) grupos iguais
def test_identical_groups_purity_near_half():
    purs = []
    for seed in range(5):
        rng = np.random.default_rng(200 + seed)
        g = rng.standard_normal((3000, 8))
        truth = (rng.random(3000) < 0.5).astype(np.int8)
        _, split = quiet(fe.infer_envs, g, None, n_steps=100, seed=seed)
        purs.append(fe.partition_purity(split, truth))
    RESULTS["identical_groups"] = purs
    print("\n[grupos iguais] purezas", np.round(purs, 3))
    assert max(purs) < 0.55


# (d) permutação e determinismo
def test_permutation_invariance_exact_and_determinism():
    rng = np.random.default_rng(300)
    g = rng.standard_t(3, (1500, 12))
    g[:400, :6] *= 2.5
    _, s1, i1 = quiet(fe.infer_envs, g, None, n_steps=100, seed=7, return_info=True)
    _, s1b = quiet(fe.infer_envs, g, None, n_steps=100, seed=7)
    np.testing.assert_array_equal(s1, s1b)
    for k in range(3):
        perm = np.random.default_rng(k).permutation(len(g))
        _, s2, i2 = quiet(fe.infer_envs, g[perm], None, n_steps=100, seed=7, return_info=True)
        assert i2["objective"] == pytest.approx(i1["objective"], rel=1e-9)
        assert fe.partition_purity(s1[perm], s2) == 1.0
    # sementes diferentes: mesmo objetivo num caso com estrutura clara
    objs = [quiet(fe.infer_envs, g, None, n_steps=100, seed=s, return_info=True)[2]["objective"]
            for s in range(5)]
    RESULTS["seed_spread"] = (min(objs), max(objs))
    print("\n[sementes] objetivo min %.6g max %.6g" % (min(objs), max(objs)))
    # 10 recomeços não chegam sempre ao mesmo ótimo local; a diferença tem de ser pequena
    assert max(objs) == pytest.approx(min(objs), rel=1e-3)


def test_duplicates_go_to_same_group_and_ties():
    rng = np.random.default_rng(301)
    base = rng.standard_normal((300, 4))
    base[:100] *= 3
    g = np.vstack([base, base])
    _, split = quiet(fe.infer_envs, g, None, n_steps=100, seed=0)
    np.testing.assert_array_equal(split[:300], split[300:])


def test_degenerate_inputs_do_not_crash():
    # todos os gradientes iguais: h~ = 0, u = 0
    g = np.ones((50, 3))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        q, split, info = fe.infer_envs(g, None, n_steps=10, seed=0, return_info=True)
    assert info["objective"] == 0.0
    assert info["converged"] is True  # u = 0 é ponto fixo
    assert any("colapso" in str(x.message) for x in w)
    assert q.dtype == np.float32 and split.dtype == np.int8
    # N = 2
    q, split = quiet(fe.infer_envs, np.array([[0.0, 1.0], [2.0, -1.0]]), None, n_steps=5, seed=0)
    assert split.shape == (2,)


def test_return_types_and_torch_input():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(302)
    g = rng.standard_normal((500, 5))
    g[:150] *= 3
    q, split = quiet(fe.infer_envs, torch.as_tensor(g, dtype=torch.float32),
                     torch.zeros(500), n_steps=50, lr=1e-3, seed=0)
    assert isinstance(q, np.ndarray) and q.dtype == np.float32
    assert isinstance(split, np.ndarray) and split.dtype == np.int8
    assert set(np.unique(q)) <= {0.0, 1.0}
    np.testing.assert_array_equal(q.astype(np.int8), split)


def test_best_restart_is_scale_invariant():
    """O objetivo escala com c^4; a escolha do melhor recomeço não deveria depender de c.

    shared/fishr_ei.py:173 compara com tolerância ABSOLUTA 1e-15: com gradientes
    pequenos fica sempre o recomeço 0. Este teste documenta o problema.
    """
    rng = np.random.default_rng(1)
    worse = 0
    total = 0
    for case in range(60):
        n, d = int(rng.integers(20, 200)), int(rng.integers(2, 10))
        g = rng.standard_t(2, (n, d))
        o1 = quiet(fe.infer_envs, g, None, n_steps=100, seed=case, return_info=True)[2]["objective"]
        c = 1e-5
        o2 = quiet(fe.infer_envs, g * c, None, n_steps=100, seed=case,
                   return_info=True)[2]["objective"] / c ** 4
        worse += o2 < o1 * (1 - 1e-9)
        total += 1
    RESULTS["scale_invariance"] = (worse, total)
    print("\n[escala] com g*1e-5 o objetivo final é pior em %d/%d casos" % (worse, total))
    assert worse == 0, "escolha do melhor recomeço depende da escala (tolerância absoluta)"


# --------------------------------------------------------------------------- #
# (e) logística real com atributo espúrio (tipo CMNIST: a cor prevê melhor que a forma)
@pytest.mark.parametrize("label_noise", [0.25, 0.10])
def test_logistic_spurious_attribute_purity(label_noise):
    rng = np.random.default_rng(400)
    n = 20000
    y0 = rng.integers(0, 2, n)
    y = np.where(rng.random(n) < label_noise, 1 - y0, y0)
    p_color = np.where(np.arange(n) < n // 2, 0.1, 0.2)
    c = np.where(rng.random(n) < p_color, 1 - y, y)
    X = np.column_stack([(2 * y0 - 1) + 0.5 * rng.standard_normal(n),
                         (2 * c - 1) + 0.1 * rng.standard_normal(n),
                         rng.standard_normal((n, 5))])
    w, p, Xb = logistic_fit(X, y)
    g = (p - y)[:, None] * Xb
    truth = (c == y).astype(np.int8)
    trivial = max(truth.mean(), 1 - truth.mean())
    _, split = quiet(fe.infer_envs, g, y, n_steps=100, seed=0)
    pur = fe.partition_purity(split, truth)
    pur_err = fe.partition_purity(fe.error_split(p, y), truth)
    RESULTS.setdefault("logistic", []).append((label_noise, w[0], w[1], pur, pur_err, trivial))
    print("\n[logística] ruído=%.2f w_forma=%.2f w_cor=%.2f pureza FishrEI=%.3f erros=%.3f trivial=%.3f"
          % (label_noise, w[0], w[1], pur, pur_err, trivial))
    assert pur > trivial  # tem de bater o trivial


# --------------------------------------------------------------------------- #
# (f) escala
@pytest.mark.parametrize("n,d", [(50000, 391), (4795, 2049)])
def test_scale_time_and_memory(n, d):
    rng = np.random.default_rng(500)
    feats = np.maximum(rng.standard_normal((n, d - 1)), 0).astype(np.float32)
    y = rng.integers(0, 2, n)
    p = 1 / (1 + np.exp(-(rng.standard_normal(n) + 2 * (2 * y - 1))))
    g = ((p - y)[:, None] * np.column_stack([feats, np.ones(n)])).astype(np.float32)
    g[: n // 7] *= 1.8  # alguma estrutura
    tracemalloc.start()
    t0 = time.time()
    _, split, info = quiet(fe.infer_envs, g, y, n_steps=1000, seed=0, return_info=True)
    dt = time.time() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    RESULTS.setdefault("scale", []).append((n, d, dt, peak / 2 ** 20, info["steps"]))
    print("\n[escala] N=%d d=%d: %.1f s, pico %.0f MiB (entrada %.0f MiB), passos=%d"
          % (n, d, dt, peak / 2 ** 20, g.nbytes / 2 ** 20, info["steps"]))
    assert split.shape == (n,)
    assert dt < 120
    assert peak < 2 * 2 ** 30


# --------------------------------------------------------------------------- #
# (g) integração com cmnist/splits.py
def _splits_module():
    pytest.importorskip("torch")
    if not os.path.exists(os.path.join(ROOT, "cmnist", "splits.py")):
        pytest.skip("cmnist/splits.py só existe no branch pessoa-b/fase-final")
    sys.path.insert(0, os.path.join(ROOT, "cmnist"))
    import splits
    return splits


def test_make_split_integration():
    splits = _splits_module()
    rng = np.random.default_rng(600)
    n = 3000
    g = rng.standard_normal((n, 391)).astype(np.float32)
    truth = (rng.random(n) < 0.15).astype(np.int8)
    g[truth == 1] *= 2.0
    y = rng.integers(0, 2, n).astype(np.int8)
    ref = {"grads": g, "y": y, "pred": y.copy(), "true_env": truth, "logits": np.zeros(n, np.float32)}
    assert splits.shared_available()
    outs = {}
    for n_steps in (1000, 5000):
        for lr in (1e-3, 1e-2):
            s = quiet(splits.make_split, "fishr_ei", ref, 101,
                      {"fishr_ei": {"n_steps": n_steps, "lr": lr}})
            assert s.dtype == np.int8 and s.shape == (n,) and set(np.unique(s)) <= {0, 1}
            outs[(n_steps, lr)] = s
    vals = list(outs.values())
    # consequência para select_inference.py: os 4 candidatos da grelha por defeito são iguais
    for s in vals[1:]:
        np.testing.assert_array_equal(s, vals[0])
    assert splits.partition_purity(vals[0], truth) > 0.95
    # _as_hard aceita o tuplo (q, split) e q sozinho
    q, sp = quiet(splits._shared.infer_envs, g, y, n_steps=10, seed=0)
    np.testing.assert_array_equal(splits._as_hard((q, sp)), sp)
    np.testing.assert_array_equal(splits._as_hard(q), sp)
    st = splits.split_stats(vals[0], np.zeros(n, bool))
    assert st["n_env0"] + st["n_env1"] == n
    e = splits.make_split("erm_errors", ref, 0)
    assert e.sum() == 0


def test_error_split_logits_handled():
    """Ronda 2: valores fora de [0,1] são tratados como logits (corte em 0, com aviso)."""
    y = np.array([1, 1, 0, 0, 1])
    logits = np.array([0.3, 2.0, -1.0, 0.2, -3.0])  # previsões por logit>0: 1,1,0,1,0
    probs = 1 / (1 + np.exp(-logits))
    expected = np.array([0, 0, 0, 1, 1])
    np.testing.assert_array_equal(fe.error_split(probs, y), expected)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fe.error_split(logits, y)
    np.testing.assert_array_equal(out, expected)
    assert any("logits" in str(x.message) for x in w)
    # probabilidades e classes duras não avisam
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fe.error_split(probs, y)
        fe.error_split((logits > 0).astype(int), y)
    # ambiguidade residual (documentada, não é erro): logits todos em [0,1] são lidos como
    # probabilidades e cortados em 0.5
    amb = np.array([0.3, 0.8])
    np.testing.assert_array_equal(fe.error_split(amb, np.array([1, 1])), [1, 0])


# --------------------------------------------------------------------------- #
# escala dos gradientes e casos degenerados
def test_small_scale_gradients_same_result():
    """Com g*1e-5 (e g/N, escala do BackPACK sem reescala) a divisão
    tem de ser a mesma (a menos da troca de rótulos) e o objetivo escala exatamente com c^4."""
    rng = np.random.default_rng(700)
    for case in range(20):
        n, d = int(rng.integers(50, 400)), int(rng.integers(2, 12))
        g = rng.standard_t(2, (n, d))
        g[: n // 5, : d // 2] *= 2.0
        _, s1, i1 = quiet(fe.infer_envs, g, None, n_steps=100, seed=case, return_info=True)
        for c in (1e-5, 1.0 / 4795):
            _, s2, i2 = quiet(fe.infer_envs, g * c, None, n_steps=100, seed=case,
                              return_info=True)
            assert i2["objective"] / c ** 4 == pytest.approx(i1["objective"], rel=1e-6)
            assert i2["best_restart"] == i1["best_restart"]
            assert fe.partition_purity(s1, s2) == 1.0


def test_identity_round2_docstring():
    """D = 2 pi_A pi_B (m_A - m_B); m_A = v_A + (gbar_A - gbar)^2;
    m_A - m_B = (v_A - v_B) + (pi_B - pi_A)(gbar_A - gbar_B)^2 (coordenada a coordenada,
    v = variância populacional dentro do grupo)."""
    rng = np.random.default_rng(701)
    for _ in range(30):
        n, d = int(rng.integers(20, 500)), int(rng.integers(1, 8))
        g = rng.standard_t(3, (n, d)) + rng.standard_normal(d)
        q = rng.random(n) < rng.uniform(0.05, 0.95)
        if q.all() or not q.any():
            continue
        A, B = g[q], g[~q]
        pa = q.mean()
        pb = 1 - pa
        gbar = g.mean(0)
        h = (g - gbar) ** 2
        mA, mB = h[q].mean(0), h[~q].mean(0)
        vA, vB = A.var(0), B.var(0)
        np.testing.assert_allclose(mA, vA + (A.mean(0) - gbar) ** 2, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(mB, vB + (B.mean(0) - gbar) ** 2, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(mA - mB, (vA - vB) + (pb - pa) * (A.mean(0) - B.mean(0)) ** 2,
                                   rtol=1e-9, atol=1e-10)
        D = ref_D(ref_h_tilde(g), q)
        np.testing.assert_allclose(D, 2 * pa * pb * (mA - mB), rtol=1e-9, atol=1e-12)
    # consequência: em divisões equilibradas uma diferença só de médias não conta
    g = np.r_[np.full((500, 1), 1.0), np.full((500, 1), -1.0)] + 0.0
    q = np.r_[np.ones(500), np.zeros(500)]
    assert fe.fishr_ei_objective(fe.centered_contributions(g), q) < 1e-25


def test_round2_defaults():
    import inspect
    sig = inspect.signature(fe.infer_envs)
    assert sig.parameters["n_restarts"].default == 20
    rng = np.random.default_rng(702)
    g = rng.standard_normal((300, 4))
    _, _, info = quiet(fe.infer_envs, g, None, n_steps=100, seed=0, return_info=True)
    assert info["n_restarts"] == 20
