import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# 1. TEORETICKÉ VÝPOČTY PRE JEDNOTLIVÉ VARIANTY BKW
# ==============================================================================
def compute_all_variants_theory(
    k: int, a: int, b: int, tau: float, theta: float = 0.05
):
    delta = 1.0 - 2.0 * tau
    w_acc = 2 ** (a - 1)
    delta_final = delta**w_acc
    p_success_eq = 0.5 + 0.5 * delta_final
    pivot_loss_once = (a - 1) * (2**b)

    # 1) Pôvodný BKW (Blum, Kalai, Wasserman 2000)
    m_single_run = a * (2**b)
    p_find_e1 = 1.0 - 1.0 / np.e

    if delta_final > 2e-12:
        n_votes_bkw = int(
            np.ceil((2.0 * np.log(1.0 / theta)) / (delta_final**2))
        )
        bkw_1bit = int(np.ceil(n_votes_bkw * (m_single_run / p_find_e1)))
        bkw_1block = int(bkw_1bit * b)
        bkw_full_k = int(bkw_1bit * k)
    else:
        n_votes_bkw = float("inf")
        bkw_1bit = float("inf")
        bkw_1block = float("inf")
        bkw_full_k = float("inf")

    # 2) BKW* (Bogos, Tramèr, Vaudenay 2016 - Theorem 4)
    if delta_final > 2e-12:
        delta_pow_neg_2a = delta ** (-(2**a))
        bkw_star_solve = (2 ** (b + 1)) * delta_pow_neg_2a * np.log(b / theta)
        bkw_star_1block = int(np.ceil(bkw_star_solve + pivot_loss_once))
        bkw_star_full_k = int(np.ceil(bkw_star_1block * (k / b)))
        bkw_star_n_prime = max(
            0.0, (bkw_star_1block - pivot_loss_once) / (2**b)
        )

        # 3) LF1 (Levieil & Fouque 2006 + Bogos et al. 2016 - FWHT)
        # Odstráni faktor 2^b v riešiacej fáze, pretože využije všetky preživšie vzorky:
        # n_LF1 = 8 * delta^(-2^a) * ln(2^b / theta) + (a - 1) * 2^b
        lf1_solve = 8.0 * delta_pow_neg_2a * np.log((2**b) / theta)
        lf1_1block = int(np.ceil(lf1_solve + pivot_loss_once))
        lf1_full_k = int(np.ceil(lf1_1block * (k / b)))

        # Klasický pôvodný horný odhad Levieil & Fouque (2006, Theorem 1):
        lf_2006_est = int(
            np.ceil(
                20.0 * np.log(4.0 * k) * (2**b) * delta_pow_neg_2a
                + pivot_loss_once
            )
        )

        # 4) LF2 (Heuristická redukcia párovaním viacerých dvojíc v triedach)
        # Vďaka amplifikácii v redukcii nepotrebuje stratiť (a-1)*2^b pivotov;
        # minimálny prah na udržanie tabuľky a kolízií je cca 3 * 2^b (pokiaľ stačí na vygenerovanie vzoriek)
        lf2_min_threshold = int(3 * (2**b))
        lf2_final_needed = int(np.ceil(lf1_solve))
        # V jednej vrstve dokáže LF2 udržať alebo rozšíriť tabuľku; orientačný spodný odhad z orákula:
        lf2_1block_est = int(max(lf2_min_threshold, min(lf1_1block, lf2_final_needed)))
        lf2_full_k_est = int(np.ceil(lf2_1block_est * (k / b)))
    else:
        bkw_star_1block = float("inf")
        bkw_star_full_k = float("inf")
        bkw_star_n_prime = float("inf")
        lf1_solve = float("inf")
        lf1_1block = float("inf")
        lf1_full_k = float("inf")
        lf_2006_est = float("inf")
        lf2_min_threshold = int(3 * (2**b))
        lf2_1block_est = float("inf")
        lf2_full_k_est = float("inf")

    return {
        "delta": delta,
        "w_acc": w_acc,
        "delta_final": delta_final,
        "p_success_eq": p_success_eq,
        "pivot_loss_once": pivot_loss_once,
        "bkw": {
            "m_single_run": m_single_run,
            "n_votes": n_votes_bkw,
            "samples_1bit": bkw_1bit,
            "samples_1block": bkw_1block,
            "samples_full_k": bkw_full_k,
        },
        "bkw_star": {
            "samples_1block": bkw_star_1block,
            "samples_full_k": bkw_star_full_k,
            "n_prime_per_bit": bkw_star_n_prime,
        },
        "lf1": {
            "solve_samples": lf1_solve,
            "samples_1block": lf1_1block,
            "samples_full_k": lf1_full_k,
            "lf_2006_est": lf_2006_est,
        },
        "lf2": {
            "min_threshold": lf2_min_threshold,
            "samples_1block_est": lf2_1block_est,
            "samples_full_k_est": lf2_full_k_est,
        },
    }


def _fmt_int(val):
    if val == float("inf") or val is None:
        return "∞"
    return f"{int(val):,}"


def _fmt_ratio(base_val, improved_val):
    if (
        base_val == float("inf")
        or improved_val == float("inf")
        or improved_val <= 0
    ):
        return "—"
    ratio = base_val / improved_val
    saved = (1.0 - improved_val / base_val) * 100.0
    return f"{ratio:.1f}× menej ({saved:.1f} %)"


# ==============================================================================
# 2. ŽIVÁ SIMULÁCIA: BKW* vs. LF1 (FWHT) vs. LF2 (HEURISTIKA + FWHT)
# ==============================================================================
def fwht(arr: np.ndarray) -> np.ndarray:
    """Rýchla Walsh-Hadamardova transformácia (FWHT) nad reálnym vektorom dĺžky 2^b."""
    res = arr.astype(float).copy()
    n = len(res)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x = res[j]
                y = res[j + h]
                res[j] = x + y
                res[j + h] = x - y
        h *= 2
    return res


def _run_pivot_reduction(X_0, c_0, e_0, a, b):
    """Štandardná BKW / LF1 redukcia: 1 pivot na triedu sa sčíta s ostatnými a zahodí."""
    X_curr = X_0.copy()
    c_curr = c_0.copy()
    e_curr = e_0.copy()

    for step in range(1, a):
        target_block = a - step
        start_col = target_block * b
        end_col = (target_block + 1) * b

        partitions = {}
        for row_idx in range(len(X_curr)):
            pattern = tuple(X_curr[row_idx, start_col:end_col].tolist())
            partitions.setdefault(pattern, []).append(row_idx)

        X_next, c_next, e_next = [], [], []
        for indices in partitions.values():
            if len(indices) >= 2:
                p_idx = indices[0]
                for other_idx in indices[1:]:
                    X_next.append(X_curr[other_idx] ^ X_curr[p_idx])
                    c_next.append(c_curr[other_idx] ^ c_curr[p_idx])
                    e_next.append(e_curr[other_idx] ^ e_curr[p_idx])

        if not X_next:
            return np.empty((0, X_0.shape[1]), dtype=int), np.array([], dtype=int), np.array([], dtype=int)

        X_curr = np.array(X_next, dtype=int)
        c_curr = np.array(c_next, dtype=int)
        e_curr = np.array(e_next, dtype=int)

    return X_curr, c_curr, e_curr


def _run_lf2_reduction(X_0, c_0, e_0, a, b, max_rows_per_step):
    """
    LF2 redukcia: v rámci tried ekvivalencie vytvára viaceré dvojice (nielen s 1 pivotom),
    čím zabraňuje poklesu počtu vzoriek a pri menšom n dokáže vzorky doplniť.
    """
    X_curr = X_0.copy()
    c_curr = c_0.copy()
    e_curr = e_0.copy()

    for step in range(1, a):
        target_block = a - step
        start_col = target_block * b
        end_col = (target_block + 1) * b

        partitions = {}
        for row_idx in range(len(X_curr)):
            pattern = tuple(X_curr[row_idx, start_col:end_col].tolist())
            partitions.setdefault(pattern, []).append(row_idx)

        max_cls_len = max((len(idxs) for idxs in partitions.values()), default=0)
        X_next, c_next, e_next = [], [], []
        stop = False

        for offset in range(1, max_cls_len):
            for indices in partitions.values():
                m_cls = len(indices)
                if offset < m_cls:
                    for pos in range(m_cls - offset):
                        i1 = indices[pos]
                        i2 = indices[pos + offset]
                        X_next.append(X_curr[i1] ^ X_curr[i2])
                        c_next.append(int(c_curr[i1] ^ c_curr[i2]))
                        e_next.append(int(e_curr[i1] ^ e_curr[i2]))
                        if len(X_next) >= max_rows_per_step:
                            stop = True
                            break
                if stop:
                    break
            if stop:
                break

        if not X_next:
            return np.empty((0, X_0.shape[1]), dtype=int), np.array([], dtype=int), np.array([], dtype=int)

        X_curr = np.array(X_next, dtype=int)
        c_curr = np.array(c_next, dtype=int)
        e_curr = np.array(e_next, dtype=int)

    return X_curr, c_curr, e_curr


def _solve_bkw_star(X_red, c_red, k, b, c_true_block):
    recovered = []
    used_samples = 0
    for bit_idx in range(b):
        target_vec = np.zeros(k, dtype=int)
        target_vec[bit_idx] = 1
        matches = (
            np.where((X_red == target_vec).all(axis=1))[0]
            if len(X_red) > 0
            else np.array([], dtype=int)
        )
        used_samples += len(matches)
        if len(matches) > 0:
            votes = c_red[matches]
            v0 = int(np.sum(votes == 0))
            v1 = int(np.sum(votes == 1))
            recovered.append(0 if v0 >= v1 else 1)
        else:
            recovered.append(-1)

    correct_bits = sum(
        1 for j in range(b) if recovered[j] == int(c_true_block[j])
    )
    return {
        "recovered": recovered,
        "block_correct": recovered == c_true_block.tolist(),
        "correct_bits": correct_bits,
        "used_samples": used_samples,
    }


def _solve_fwht(X_red, c_red, b, c_true_block):
    size = 2**b
    if len(X_red) == 0:
        return {
            "recovered": [-1] * b,
            "block_correct": False,
            "correct_bits": 0,
            "used_samples": 0,
            "scores": np.zeros(size),
        }

    # Prevod prvých b bitov na indexy 0 .. 2^b - 1
    weights = np.array([1 << j for j in range(b)], dtype=int)
    indices = X_red[:, :b] @ weights

    # Nulové vektory (u = 0) nenesú žiadnu informáciu o s, vynecháme ich
    nonzero_mask = indices != 0
    nz_indices = indices[nonzero_mask]
    nz_signs = np.where(c_red[nonzero_mask] == 0, 1.0, -1.0)

    hist = np.zeros(size, dtype=float)
    np.add.at(hist, nz_indices, nz_signs)

    scores = fwht(hist)
    best_g = int(np.argmax(scores))
    recovered = [(best_g >> j) & 1 for j in range(b)]
    correct_bits = sum(
        1 for j in range(b) if recovered[j] == int(c_true_block[j])
    )

    return {
        "recovered": recovered,
        "block_correct": recovered == c_true_block.tolist(),
        "correct_bits": correct_bits,
        "used_samples": int(np.sum(nonzero_mask)),
        "scores": scores,
    }


def simulate_all_variants(a, b, n_samples, tau, seed, lf2_target_rows):
    k = a * b
    rng = np.random.default_rng(seed)
    c_true = rng.integers(0, 2, size=k)
    c_true_block = c_true[:b]

    X_0 = rng.integers(0, 2, size=(n_samples, k))
    e_0 = (rng.random(n_samples) < tau).astype(int)
    c_0 = (X_0 @ c_true + e_0) % 2

    # 1) Redukcia pre BKW* a LF1 (rovnaká pivotná redukcia)
    t0 = time.perf_counter()
    X_piv, c_piv, _ = _run_pivot_reduction(X_0, c_0, e_0, a, b)
    t_piv = time.perf_counter() - t0

    # Riešenie BKW*
    t1 = time.perf_counter()
    res_bkw_star = _solve_bkw_star(X_piv, c_piv, k, b, c_true_block)
    t_bkw_star = (t_piv + (time.perf_counter() - t1)) * 1000.0

    # Riešenie LF1 (FWHT)
    t2 = time.perf_counter()
    res_lf1 = _solve_fwht(X_piv, c_piv, b, c_true_block)
    t_lf1 = (t_piv + (time.perf_counter() - t2)) * 1000.0

    # 2) Redukcia + riešenie LF2 (heuristické párovanie + FWHT)
    t3 = time.perf_counter()
    X_lf2, c_lf2, _ = _run_lf2_reduction(
        X_0, c_0, e_0, a, b, max_rows_per_step=lf2_target_rows
    )
    res_lf2 = _solve_fwht(X_lf2, c_lf2, b, c_true_block)
    t_lf2 = (time.perf_counter() - t3) * 1000.0

    return {
        "c_true": c_true,
        "c_true_block": c_true_block,
        "bkw_star": {
            **res_bkw_star,
            "surviving": len(X_piv),
            "time_ms": t_bkw_star,
        },
        "lf1": {
            **res_lf1,
            "surviving": len(X_piv),
            "time_ms": t_lf1,
        },
        "lf2": {
            **res_lf2,
            "surviving": len(X_lf2),
            "time_ms": t_lf2,
        },
    }


# ==============================================================================
# 3. OPTIMALIZÁTOR PRE VEĽKÉ KRYPTOGRAFICKÉ ROZMERY (V LOG2 ŠKÁLE)
# ==============================================================================
def _log2_add_exp(log2_x: float, log2_y: float) -> float:
    hi = max(log2_x, log2_y)
    lo = min(log2_x, log2_y)
    return hi + float(np.log2(1.0 + 2.0 ** (lo - hi)))


def optimize_large_k(k_big: int, tau_big: float, theta_big: float):
    delta = 1.0 - 2.0 * tau_big
    neg_log2_delta = -float(np.log2(delta))
    p_find_e1 = 1.0 - 1.0 / np.e

    best = {
        "bkw": {"log2_n": float("inf")},
        "bkw_star": {"log2_n": float("inf")},
        "lf1": {"log2_n": float("inf")},
    }

    for a in range(2, 22):
        b = int(np.ceil(k_big / a))
        if b < 1:
            continue

        # Akumulácia 2^a * (-log2(delta))
        acc_term = (2.0**a) * neg_log2_delta
        if acc_term > 1000:
            continue

        log2_discard = float(np.log2(a - 1) + b)

        # Pôvodný BKW (k bitov)
        log2_bkw_1bit = (
            float(np.log2((2.0 * np.log(1.0 / theta_big)) / p_find_e1))
            + float(np.log2(a))
            + b
            + acc_term
        )
        log2_bkw_k = float(np.log2(k_big)) + log2_bkw_1bit
        if log2_bkw_k < best["bkw"]["log2_n"]:
            best["bkw"] = {"log2_n": log2_bkw_k, "a": a, "b": b}

        # BKW* (celý kľúč k = a blokov)
        log2_star_solve = (
            (b + 1.0)
            + acc_term
            + float(np.log2(max(np.log(b / theta_big), 1e-9)))
        )
        log2_star_1blk = _log2_add_exp(log2_star_solve, log2_discard)
        log2_star_k = float(np.log2(a)) + log2_star_1blk
        if log2_star_k < best["bkw_star"]["log2_n"]:
            best["bkw_star"] = {"log2_n": log2_star_k, "a": a, "b": b}

        # LF1 (FWHT, celý kľúč k = a blokov)
        log2_lf1_solve = (
            3.0
            + acc_term
            + float(np.log2(b * np.log(2.0) + np.log(1.0 / theta_big)))
        )
        log2_lf1_1blk = _log2_add_exp(log2_lf1_solve, log2_discard)
        log2_lf1_k = float(np.log2(a)) + log2_lf1_1blk
        if log2_lf1_k < best["lf1"]["log2_n"]:
            best["lf1"] = {"log2_n": log2_lf1_k, "a": a, "b": b}

    return best


# ==============================================================================
# 4. HLAVNÉ RENDEROVANIE STRÁNKY
# ==============================================================================
def render():
    st.header("Porovnávanie rôznych vylepšení BKW algoritmu")
    st.caption(
        "Komplexné porovnanie vývoja algoritmov na riešenie problému LPN: od pôvodného BKW (2000), "
        "cez praktický BKW* (2016), rýchlu Walsh-Hadamardovu transformáciu LF1 a heuristiku LF2 (2006), "
        "až po redukciu pomocou pokrývajúcich kódov (Covering Codes, 2014)."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        a = st.number_input(
            "Počet blokov (a)",
            min_value=2,
            max_value=5,
            value=3,
            key="cmp_a",
            help="Počet blokov kľúča s. Redukcia prebieha v (a - 1) krokoch.",
        )
        b = st.number_input(
            "Šírka bloku (b)",
            min_value=1,
            max_value=4,
            value=2,
            key="cmp_b",
            help="Veľkosť jedného bloku v bitoch. Určuje 2^b tried ekvivalencie.",
        )
        k = int(a * b)
        st.caption(f"Dimenzia kľúča: **k = {k} bitov**")

    with col2:
        tau = st.slider(
            "Chybovosť šumu (τ / η)",
            min_value=0.01,
            max_value=0.40,
            value=0.10,
            step=0.01,
            key="cmp_tau",
            help="Pravdepodobnosť chyby e = 1 v LPN rovnici c = ⟨v, s⟩ ⊕ e.",
        )
        theta = st.selectbox(
            "Tolerancia zlyhania (θ)",
            [0.05, 0.10, 0.20, 0.333],
            index=0,
            key="cmp_theta",
            help="Maximálna tolerovaná pravdepodobnosť chyby odhadu (istota 1 - θ).",
        )

    theory = compute_all_variants_theory(k, a, b, tau, theta)

    with col3:
        rec_loss = theory["pivot_loss_once"]
        default_sim_n = (
            min(max(theory["lf1"]["samples_1block"], rec_loss + 40), 15000)
            if theory["lf1"]["samples_1block"] != float("inf")
            else 500
        )
        n_sim = st.number_input(
            "Vzorky z orákula pre simuláciu (n)",
            min_value=int(rec_loss + 10),
            max_value=50000,
            value=int(default_sim_n),
            step=50,
            key="cmp_n_sim",
            help="Počet počiatočných LPN vzoriek, na ktorých naraz otestujeme BKW*, LF1 aj LF2.",
        )
        st.caption(f"Strata pivotov v 1 redukcii: **{rec_loss} vzoriek**")

    with col4:
        seed = st.number_input(
            "Základný seed",
            min_value=1,
            max_value=99999,
            value=42,
            key="cmp_seed",
        )
        lf2_cap = st.number_input(
            "Max. veľkosť tabuľky v LF2",
            min_value=int(max(n_sim, 100)),
            max_value=5000,
            value=int(min(max(n_sim * 2, 400), 2500)),
            step=100,
            key="cmp_lf2_cap",
            help="Maximálny počet dvojíc, ktoré LF2 vytvorí v každom kroku redukcie.",
        )

    st.divider()

    # --------------------------------------------------------------------------
    # SEKCIA 1: TABUĽKA POROVNANIA VŠETKÝCH VYLEPŠENÍ
    # --------------------------------------------------------------------------
    st.subheader("1. Teoretické porovnanie variantov BKW")

    bkw_1bit = theory["bkw"]["samples_1bit"]
    bkw_1blk = theory["bkw"]["samples_1block"]
    bkw_full = theory["bkw"]["samples_full_k"]

    star_1blk = theory["bkw_star"]["samples_1block"]
    star_full = theory["bkw_star"]["samples_full_k"]

    lf1_1blk = theory["lf1"]["samples_1block"]
    lf1_full = theory["lf1"]["samples_full_k"]

    lf2_1blk = theory["lf2"]["samples_1block_est"]
    lf2_full = theory["lf2"]["samples_full_k_est"]

    rows = [
        {
            "Algoritmus / Vylepšenie": "Pôvodný BKW (2000)",
            "Redukcia (eliminácia blokov)": "1 pivot na triedu (zahodený), každý hlas nové dáta",
            "Riešenie (odhad tajomstva)": "Hľadá len vektor e₁ → 1 bit (s₁)",
            "Využitie preživších vzoriek": "Veľmi nízke (zahodí aj iné vektory váhy 1)",
            "Vzorky z orákula (1 blok)": _fmt_int(bkw_1blk)
            + (f" ({_fmt_int(bkw_1bit)} / bit)" if b > 1 else ""),
            f"Vzorky z orákula (celé k = {k})": _fmt_int(bkw_full),
            "Úspora vs. Pôvodný BKW": "Základ (1.0×)",
            "Čas riešenia & Pamäť": "O(N·M) | Malá RAM (len M riadkov)",
        },
        {
            "Algoritmus / Vylepšenie": "BKW* (Bogos et al., 2016)",
            "Redukcia (eliminácia blokov)": "1 pivot na triedu, vzorky sa recyklujú v 1 behu",
            "Riešenie (odhad tajomstva)": f"Väčšinové hlasovanie na e₁..e_{b} → {b} bitov naraz",
            "Využitie preživších vzoriek": f"Čiastočné (~ b / 2^b = {b / (2**b) * 100:.1f} % preživších)",
            "Vzorky z orákula (1 blok)": _fmt_int(star_1blk),
            f"Vzorky z orákula (celé k = {k})": _fmt_int(star_full),
            "Úspora vs. Pôvodný BKW": _fmt_ratio(bkw_full, star_full),
            "Čas riešenia & Pamäť": "O(n') | Veľká RAM (všetkých n riadkov)",
        },
        {
            "Algoritmus / Vylepšenie": "LF1 – BKW + FWHT (Levieil & Fouque, 2006)",
            "Redukcia (eliminácia blokov)": "Rovnaká ako BKW* (1 pivot na triedu, nezávislé vzorky)",
            "Riešenie (odhad tajomstva)": f"Fast Walsh-Hadamard (FWHT) → {b} bitov naraz",
            "Využitie preživších vzoriek": "Úplné (100 % nenulových vektorov po redukcii)",
            "Vzorky z orákula (1 blok)": _fmt_int(lf1_1blk),
            f"Vzorky z orákula (celé k = {k})": _fmt_int(lf1_full),
            "Úspora vs. Pôvodný BKW": _fmt_ratio(bkw_full, lf1_full),
            "Čas riešenia & Pamäť": "O(n' + b·2^b) | Veľká RAM, menej dát než BKW*",
        },
        {
            "Algoritmus / Vylepšenie": "LF2 – Heuristika párovania (Levieil & Fouque, 2006)",
            "Redukcia (eliminácia blokov)": "Páruje viac dvojíc v triedach (udrží / amplifikuje počet)",
            "Riešenie (odhad tajomstva)": f"Fast Walsh-Hadamard (FWHT) → {b} bitov naraz",
            "Využitie preživších vzoriek": "Úplné + zosilnenie počtu (za cenu závislosti rovníc)",
            "Vzorky z orákula (1 blok)": f"od {theory['lf2']['min_threshold']:,} (odhad ~{_fmt_int(lf2_1blk)})",
            f"Vzorky z orákula (celé k = {k})": f"~{_fmt_int(lf2_full)} (heuristika)",
            "Úspora vs. Pôvodný BKW": _fmt_ratio(bkw_full, lf2_full),
            "Čas riešenia & Pamäť": "O(n' + b·2^b) | Najmenší nárok na orákulum",
        },
        {
            "Algoritmus / Vylepšenie": "Covering Codes BKW (Guo, Johansson, Löndahl, 2014)",
            "Redukcia (eliminácia blokov)": "Približná redukcia do najbližších slov lineárneho kódu",
            "Riešenie (odhad tajomstva)": "Subspace Hypothesis Testing (zovšeobecnená FWHT)",
            "Využitie preživších vzoriek": "Úplné (nuluje širšie bloky než b bitov za cenu šumu)",
            "Vzorky z orákula (1 blok)": "Menšie ako LF1 pri veľkom k (závisí od kódu)",
            f"Vzorky z orákula (celé k = {k})": "Najnižšia asymptotika pre veľké LPN",
            "Úspora vs. Pôvodný BKW": "Láme bariéru 2^b na krok",
            "Čas riešenia & Pamäť": "Vyšší zložitejší predkód + FWHT",
        },
    ]

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Vzorce jednotlivých vylepšení (kliknite pre zobrazenie)"):
        st.markdown(
            f"""
            Pre aktuálne parametre $a = {a}$, $b = {b}$, $k = {k}$, šum $\\tau = {tau:.2f}$ ($\\delta = 1 - 2\\tau = {theory['delta']:.2f}$), $\\delta' = \\delta^{{2^{{a-1}}}} = {theory['delta_final']:.4e}$ a toleranciu $\\theta = {theta:.3f}$:

            1. **Pôvodný BKW (2000):**
               $$n_{{\\text{{1 bit}}}} = \\left\\lceil \\frac{{2\\ln(1/\\theta)}}{{(\\delta')^2}} \\right\\rceil \\cdot \\frac{{a \\cdot 2^b}}{{1 - 1/e}}, \\qquad n_{{\\text{{celé }}k}} = k \\cdot n_{{\\text{{1 bit}}}}$$

            2. **BKW\\* (Bogos, Tramèr, Vaudenay 2016 – Theorem 4):**
               Využíva len vektory s váhou 1 (pravdepodobnosť výskytu $1/2^b$):
               $$n_{{\\text{{1 blok}}}} = 2^{{b+1}} \\delta^{{-2^a}} \\ln\\left(\\frac{{b}}{{\\theta}}\\right) + (a - 1)2^b, \\qquad n_{{\\text{{celé }}k}} = a \\cdot n_{{\\text{{1 blok}}}}$$

            3. **LF1 – BKW + FWHT (Levieil & Fouque 2006 / Bogos et al. 2016):**
               FWHT spracuje **všetky** preživšie vzorky naraz, preto vypadne násobiaci faktor $2^b$ z riešiacej fázy:
               $$n_{{\\text{{1 blok}}}} = 8 \\delta^{{-2^a}} \\ln\\left(\\frac{{2^b}}{{\\theta}}\\right) + (a - 1)2^b, \\qquad n_{{\\text{{celé }}k}} = a \\cdot n_{{\\text{{1 blok}}}}$$
               *(Pôvodný konzervatívny horný odhad Levieil & Fouque z r. 2006 dáva pre porovnanie až $\\mathbf{{{_fmt_int(theory['lf1']['lf_2006_est'])}}}$ vzoriek na 1 blok).*

            4. **LF2 – Heuristická redukcia:**
               Párovaním viacerých dvojíc v rámci tried ekvivalencie udrží alebo zväčší počet vzoriek na vrstvu, čím odstráni stratu $(a - 1)2^b$ pivotov a potrebuje len dostatok vzoriek na počiatočné kolízie (rádovo od $3 \\cdot 2^b = {theory['lf2']['min_threshold']}$ vzoriek), za cenu štatistickej závislosti výsledných rovníc.

            5. **Covering Codes (Guo, Johansson, Löndahl 2014):**
               Namiesto presnej zhody na $b$ bitoch hľadá zhodu v pokrývajúcom kóde $[n_c, k_c]$ s polomerom $d$ – zmenšuje viac bitov v jednom kroku pri rovnakej veľkosti pamäte, za cenu pridaného „kódovacieho šumu“.
            """
        )

    # --------------------------------------------------------------------------
    # SEKCIA 2: GRAFY TEORETICKEJ SPOTREBY Z ORÁKULA
    # --------------------------------------------------------------------------
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        if bkw_1blk != float("inf") and star_1blk != float("inf") and lf1_1blk != float("inf"):
            fig_bar = go.Figure()
            cats = [f"1 blok ({b} bitov)", f"Celý kľúč ({k} bitov)"]
            fig_bar.add_trace(
                go.Bar(
                    name="Pôvodný BKW (2000)",
                    x=cats,
                    y=[bkw_1blk, bkw_full],
                    marker_color="#ff7f0e",
                    text=[f"{bkw_1blk:,}", f"{bkw_full:,}"],
                    textposition="auto",
                )
            )
            fig_bar.add_trace(
                go.Bar(
                    name="BKW* (2016)",
                    x=cats,
                    y=[star_1blk, star_full],
                    marker_color="#1f77b4",
                    text=[f"{star_1blk:,}", f"{star_full:,}"],
                    textposition="auto",
                )
            )
            fig_bar.add_trace(
                go.Bar(
                    name="LF1 – FWHT (2006/2016)",
                    x=cats,
                    y=[lf1_1blk, lf1_full],
                    marker_color="#2ca02c",
                    text=[f"{lf1_1blk:,}", f"{lf1_full:,}"],
                    textposition="auto",
                )
            )
            fig_bar.update_layout(
                barmode="group",
                title="Teoretická spotreba vzoriek z orákula",
                yaxis_title="Počet vzoriek z orákula",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("Pri aktuálnom šume a počte blokov je bias príliš nízky na vykreslenie grafu.")

    with g_col2:
        taus = np.linspace(0.02, 0.35, 34)
        y_bkw, y_star, y_lf1 = [], [], []
        valid_taus = []
        for t_val in taus:
            th = compute_all_variants_theory(k, a, b, float(t_val), theta)
            if th["bkw"]["samples_full_k"] != float("inf"):
                valid_taus.append(float(t_val))
                y_bkw.append(th["bkw"]["samples_full_k"])
                y_star.append(th["bkw_star"]["samples_full_k"])
                y_lf1.append(th["lf1"]["samples_full_k"])

        if valid_taus:
            fig_curve = go.Figure()
            fig_curve.add_trace(
                go.Scatter(
                    x=valid_taus,
                    y=y_bkw,
                    mode="lines",
                    name="Pôvodný BKW",
                    line=dict(color="#ff7f0e", width=2.5),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=valid_taus,
                    y=y_star,
                    mode="lines",
                    name="BKW*",
                    line=dict(color="#1f77b4", width=2.5),
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=valid_taus,
                    y=y_lf1,
                    mode="lines",
                    name="LF1 (FWHT)",
                    line=dict(color="#2ca02c", width=2.5),
                )
            )
            fig_curve.add_vline(
                x=tau,
                line_dash="dash",
                line_color="gray",
                annotation_text=f"aktuálne τ={tau:.2f}",
            )
            fig_curve.update_layout(
                title=f"Vplyv šumu τ na spotrebu pre celý kľúč (k={k}, a={a}, b={b})",
                xaxis_title="Chybovosť šumu (τ)",
                yaxis_title="Vzorky z orákula (log škála)",
                yaxis_type="log",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_curve, use_container_width=True)

    st.divider()

    # --------------------------------------------------------------------------
    # SEKCIA 3: ŽIVÁ SIMULÁCIA NA ROVNAKÝCH VZORKÁCH (BKW* vs. LF1 vs. LF2)
    # --------------------------------------------------------------------------
    st.subheader(
        f"2. Živá porovnávacia simulácia na rovnakom vstupe (n = {n_sim:,} vzoriek)"
    )
    st.caption(
        "Všetky tri praktické algoritmy dostanú identickú sadu n počiatočných LPN vzoriek z orákula. "
        "Skúste znížiť n (napr. pod minimum pre BKW*) a sledujte, ako LF1 vďaka FWHT a LF2 vďaka párovaniu stále dokážu odhaliť blok."
    )

    sim = simulate_all_variants(a, b, int(n_sim), tau, int(seed), int(lf2_cap))
    true_blk = sim["c_true_block"].tolist()

    sim_table = [
        {
            "Algoritmus": "BKW* (váha 1 + väčšina)",
            "Skutočný 1. blok": str(true_blk),
            "Odhadnutý 1. blok": str(sim["bkw_star"]["recovered"]),
            "Celý blok správne": "✅ Áno" if sim["bkw_star"]["block_correct"] else "❌ Nie",
            "Uhádnuté bity": f"{sim['bkw_star']['correct_bits']} / {b}",
            "Vzorky po redukcii": f"{sim['bkw_star']['surviving']:,}",
            "Reálne využité v riešení": f"{sim['bkw_star']['used_samples']:,}",
            "Čas behu": f"{sim['bkw_star']['time_ms']:.2f} ms",
        },
        {
            "Algoritmus": "LF1 (pivoty + FWHT)",
            "Skutočný 1. blok": str(true_blk),
            "Odhadnutý 1. blok": str(sim["lf1"]["recovered"]),
            "Celý blok správne": "✅ Áno" if sim["lf1"]["block_correct"] else "❌ Nie",
            "Uhádnuté bity": f"{sim['lf1']['correct_bits']} / {b}",
            "Vzorky po redukcii": f"{sim['lf1']['surviving']:,}",
            "Reálne využité v riešení": f"{sim['lf1']['used_samples']:,}",
            "Čas behu": f"{sim['lf1']['time_ms']:.2f} ms",
        },
        {
            "Algoritmus": "LF2 (párovanie + FWHT)",
            "Skutočný 1. blok": str(true_blk),
            "Odhadnutý 1. blok": str(sim["lf2"]["recovered"]),
            "Celý blok správne": "✅ Áno" if sim["lf2"]["block_correct"] else "❌ Nie",
            "Uhádnuté bity": f"{sim['lf2']['correct_bits']} / {b}",
            "Vzorky po redukcii": f"{sim['lf2']['surviving']:,}",
            "Reálne využité v riešení": f"{sim['lf2']['used_samples']:,}",
            "Čas behu": f"{sim['lf2']['time_ms']:.2f} ms",
        },
    ]

    st.dataframe(pd.DataFrame(sim_table), use_container_width=True, hide_index=True)

    # Graf FWHT spektra pre LF1 a LF2
    true_g = sum(int(true_blk[j]) << j for j in range(b))
    cand_labels = [
        "".join(str((g >> j) & 1) for j in range(b))
        + (" ★" if g == true_g else "")
        for g in range(2**b)
    ]

    fig_fwht = go.Figure()
    fig_fwht.add_trace(
        go.Bar(
            name="LF1 (FWHT skóre)",
            x=cand_labels,
            y=sim["lf1"]["scores"],
            marker_color="#2ca02c",
        )
    )
    fig_fwht.add_trace(
        go.Bar(
            name="LF2 (FWHT skóre)",
            x=cand_labels,
            y=sim["lf2"]["scores"],
            marker_color="#9467bd",
        )
    )
    fig_fwht.update_layout(
        barmode="group",
        title="Walsh-Hadamardovo spektrum kandidátov na 1. blok (★ = skutočný tajný blok)",
        xaxis_title=f"Kandidát na blok s₁..s_{b}",
        yaxis_title="FWHT korelačné skóre S(g)",
        height=330,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_fwht, use_container_width=True)

    st.divider()

    # --------------------------------------------------------------------------
    # SEKCIA 4: ŠKÁLOVANIE NA KRYPTOGRAFICKÉ PARAMETRE (LOG2 ŠKÁLA)
    # --------------------------------------------------------------------------
    st.subheader("3. Škálovanie na reálne kryptografické rozmery (log₂ komplexita)")
    st.caption(
        "Pre veľké rozmery kľúča (napr. LPN-128 alebo LPN-512) automaticky vyhľadáme optimálne delenie (a, b), "
        "ktoré minimalizuje potrebný počet vzoriek z orákula (vyjadrený ako 2^x)."
    )

    c_big1, c_big2, c_big3 = st.columns(3)
    with c_big1:
        k_big = st.selectbox(
            "Veľkosť kľúča (k):",
            [64, 128, 256, 512],
            index=1,
            key="cmp_k_big",
        )
    with c_big2:
        tau_big = st.selectbox(
            "Štandardný šum (τ):",
            [0.05, 0.125, 0.25],
            index=1,
            key="cmp_tau_big",
        )
    with c_big3:
        theta_big = st.selectbox(
            "Cieľová chyba (θ):",
            [0.05, 0.10, 0.333],
            index=0,
            key="cmp_theta_big",
        )

    opt = optimize_large_k(int(k_big), float(tau_big), float(theta_big))

    big_rows = [
        {
            "Algoritmus": "Pôvodný BKW (2000)",
            "Optimálne (a, b)": f"a = {opt['bkw']['a']}, b = {opt['bkw']['b']}",
            "Potrebné vzorky (log₂ n)": f"2^{opt['bkw']['log2_n']:.2f}",
            "Poznámka": "Najvyššia spotreba (žiadna recyklácia medzi bitmi)",
        },
        {
            "Algoritmus": "BKW* (Bogos et al., 2016)",
            "Optimálne (a, b)": f"a = {opt['bkw_star']['a']}, b = {opt['bkw_star']['b']}",
            "Potrebné vzorky (log₂ n)": f"2^{opt['bkw_star']['log2_n']:.2f}",
            "Poznámka": f"Úspora {opt['bkw']['log2_n'] - opt['bkw_star']['log2_n']:.2f} bitov oproti BKW",
        },
        {
            "Algoritmus": "LF1 – FWHT (Levieil & Fouque, 2006)",
            "Optimálne (a, b)": f"a = {opt['lf1']['a']}, b = {opt['lf1']['b']}",
            "Potrebné vzorky (log₂ n)": f"2^{opt['lf1']['log2_n']:.2f}",
            "Poznámka": f"Úspora {opt['bkw']['log2_n'] - opt['lf1']['log2_n']:.2f} bitov oproti BKW (a {opt['bkw_star']['log2_n'] - opt['lf1']['log2_n']:.2f} bitov oproti BKW*)",
        },
    ]
    st.dataframe(pd.DataFrame(big_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render()