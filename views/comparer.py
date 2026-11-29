import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# 1. TEORETICKÉ VÝPOČTY PRE PÔVODNÝ BKW A BKW*
# ==============================================================================
def compute_bkw_vs_bkw_star_theory(
    k: int, a: int, b: int, tau: float, theta: float = 0.05
):
    delta = 1.0 - 2.0 * tau
    w_acc = 2 ** (a - 1)
    delta_final = delta**w_acc
    p_success_eq = 0.5 + 0.5 * delta_final
    pivot_loss_once = (a - 1) * (2**b)

    # 1) Pôvodný BKW (Blum, Kalai, Wasserman 2000)
    m_single_run = a * (2**b)
    p_find_e1 = 1.0 - 1.0 / np.e  # cca 63.2 %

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
    else:
        bkw_star_solve = float("inf")
        bkw_star_1block = float("inf")
        bkw_star_full_k = float("inf")
        bkw_star_n_prime = float("inf")

    return {
        "delta": delta,
        "w_acc": w_acc,
        "delta_final": delta_final,
        "p_success_eq": p_success_eq,
        "pivot_loss_once": pivot_loss_once,
        "bkw": {
            "m_single_run": m_single_run,
            "p_find_e1": p_find_e1,
            "n_votes": n_votes_bkw,
            "samples_1bit": bkw_1bit,
            "samples_1block": bkw_1block,
            "samples_full_k": bkw_full_k,
        },
        "bkw_star": {
            "solve_samples": bkw_star_solve,
            "samples_1block": bkw_star_1block,
            "samples_full_k": bkw_star_full_k,
            "n_prime_per_bit": bkw_star_n_prime,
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
# 2. ŽIVÁ SIMULÁCIA: PÔVODNÝ BKW vs. BKW* NA ROVNAKÝCH VZORKÁCH
# ==============================================================================
def _run_pivot_reduction(X_0, c_0, a, b):
    """Štandardná pivotná redukcia: 1 pivot na triedu sa sčíta s ostatnými a zahodí."""
    X_curr = X_0.copy()
    c_curr = c_0.copy()

    for step in range(1, a):
        target_block = a - step
        start_col = target_block * b
        end_col = (target_block + 1) * b

        partitions = {}
        for row_idx in range(len(X_curr)):
            pattern = tuple(X_curr[row_idx, start_col:end_col].tolist())
            partitions.setdefault(pattern, []).append(row_idx)

        X_next, c_next = [], []
        for indices in partitions.values():
            if len(indices) >= 2:
                p_idx = indices[0]
                for other_idx in indices[1:]:
                    X_next.append(X_curr[other_idx] ^ X_curr[p_idx])
                    c_next.append(c_curr[other_idx] ^ c_curr[p_idx])

        if not X_next:
            return np.empty((0, X_0.shape[1]), dtype=int), np.array([], dtype=int)

        X_curr = np.array(X_next, dtype=int)
        c_curr = np.array(c_next, dtype=int)

    return X_curr, c_curr


def _solve_bkw_star(X_red, c_red, k, b, c_true_block):
    recovered = []
    votes_per_bit = []

    for bit_idx in range(b):
        target_vec = np.zeros(k, dtype=int)
        target_vec[bit_idx] = 1
        matches = (
            np.where((X_red == target_vec).all(axis=1))[0]
            if len(X_red) > 0
            else np.array([], dtype=int)
        )
        votes_per_bit.append(len(matches))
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
        "s1_correct": recovered[0] == int(c_true_block[0]),
        "correct_bits": correct_bits,
        "votes_s1": votes_per_bit[0] if votes_per_bit else 0,
        "used_samples": sum(votes_per_bit),
    }


def simulate_bkw_and_bkw_star(a, b, n_samples, tau, seed):
    k = a * b
    rng = np.random.default_rng(seed)
    c_true = rng.integers(0, 2, size=k)
    c_true_block = c_true[:b]

    # Spoločná množina n vzoriek z orákula
    X_0 = rng.integers(0, 2, size=(n_samples, k))
    e_0 = (rng.random(n_samples) < tau).astype(int)
    c_0 = (X_0 @ c_true + e_0) % 2

    # 1) BKW* – spracuje všetkých n vzoriek v 1 behu
    t0 = time.perf_counter()
    X_piv, c_piv = _run_pivot_reduction(X_0, c_0, a, b)
    res_bkw_star = _solve_bkw_star(X_piv, c_piv, k, b, c_true_block)
    t_bkw_star_ms = (time.perf_counter() - t0) * 1000.0

    # 2) Pôvodný BKW – rovnaký rozpočet n vzoriek rozdelí na nezávislé behy veľkosti M = a * 2^b
    t1 = time.perf_counter()
    m_bkw = a * (2**b)
    n_runs = n_samples // m_bkw
    e_1 = np.zeros(k, dtype=int)
    e_1[0] = 1

    votes_0, votes_1 = 0, 0
    for r in range(n_runs):
        start = r * m_bkw
        end = start + m_bkw
        X_run, c_run = _run_pivot_reduction(X_0[start:end], c_0[start:end], a, b)
        if len(X_run) > 0:
            matches = np.where((X_run == e_1).all(axis=1))[0]
            if len(matches) > 0:
                vote = int(c_run[matches[0]])
                if vote == 0:
                    votes_0 += 1
                else:
                    votes_1 += 1

    valid_votes = votes_0 + votes_1
    if valid_votes > 0:
        guessed_s1 = 0 if votes_0 >= votes_1 else 1
    else:
        guessed_s1 = -1

    t_bkw_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "c_true": c_true,
        "c_true_block": c_true_block,
        "bkw": {
            "m_per_run": m_bkw,
            "n_runs": n_runs,
            "samples_used_total": n_runs * m_bkw,
            "guessed_s1": guessed_s1,
            "s1_correct": guessed_s1 == int(c_true_block[0]),
            "votes_0": votes_0,
            "votes_1": votes_1,
            "votes_s1": valid_votes,
            "time_ms": t_bkw_ms,
        },
        "bkw_star": {
            **res_bkw_star,
            "surviving": len(X_piv),
            "time_ms": t_bkw_star_ms,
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
    }

    for a in range(2, 22):
        b = int(np.ceil(k_big / a))
        if b < 1:
            continue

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

    return best


# ==============================================================================
# 4. HLAVNÉ RENDEROVANIE STRÁNKY
# ==============================================================================
def render():
    st.header("Porovnanie: Pôvodný BKW vs. BKW*")
    st.caption(
        "Porovnanie pôvodného algoritmu BKW (2000) a praktického BKW* (2016) "
        "pri rovnakých nastaveniach – koľko vzoriek potrebujú z orákula a ako sa líšia v praxi."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        a = st.number_input(
            "Počet blokov (a)",
            min_value=2,
            max_value=5,
            value=3,
            key="cmp_a",
            help="Na koľko blokov rozdelíme tajný kľúč. Eliminácia má (a - 1) krokov.",
        )
        b = st.number_input(
            "Šírka bloku (b)",
            min_value=1,
            max_value=4,
            value=2,
            key="cmp_b",
            help="Počet bitov v jednom bloku.",
        )
        k = int(a * b)
        st.caption(f"Dĺžka kľúča: **k = {k} bitov**")

    with col2:
        tau = st.slider(
            "Pravdepodobnosť chyby (τ)",
            min_value=0.01,
            max_value=0.40,
            value=0.10,
            step=0.01,
            key="cmp_tau",
            help="Šanca, že sa vo vzorke z orákula objaví chyba (e = 1).",
        )
        theta = st.selectbox(
            "Riziko zlyhania (θ)",
            [0.05, 0.10, 0.20, 0.333],
            index=0,
            key="cmp_theta",
            help="Najväčšia povolená šanca, že odhad vyjde nesprávne (spoľahlivosť je 1 - θ).",
        )

    theory = compute_bkw_vs_bkw_star_theory(k, a, b, tau, theta)
    m_bkw_min = theory["bkw"]["m_single_run"]

    with col3:
        rec_loss = theory["pivot_loss_once"]
        min_sim_n = int(max(m_bkw_min, rec_loss + 10))
        default_sim_n = (
            min(max(theory["bkw_star"]["samples_1block"], min_sim_n), 15000)
            if theory["bkw_star"]["samples_1block"] != float("inf")
            else 300
        )
        n_sim = st.number_input(
            "Počet vzoriek pre simuláciu (n)",
            min_value=min_sim_n,
            max_value=50000,
            value=int(default_sim_n),
            step=20,
            key="cmp_n_sim",
            help="Koľko vzoriek z orákula dostanú oba algoritmy v živej simulácii.",
        )
        seed = st.number_input(
            "Seed simulácie",
            min_value=1,
            max_value=99999,
            value=42,
            key="cmp_seed",
            help="Počiatočná hodnota pre opakovanie rovnakého pokusu.",
        )
        st.caption(
            f"Strata pivotov: max. **{rec_loss}** | Min. pre 1 beh BKW: **M = {m_bkw_min}**"
        )

    st.divider()

    # --------------------------------------------------------------------------
    # SEKCIA 1: TABUĽKA TEORETICKÉHO POROVNANIA
    # --------------------------------------------------------------------------
    st.subheader("1. Teoretické porovnanie")

    bkw_1bit = theory["bkw"]["samples_1bit"]
    bkw_1blk = theory["bkw"]["samples_1block"]
    bkw_full = theory["bkw"]["samples_full_k"]

    star_1blk = theory["bkw_star"]["samples_1block"]
    star_full = theory["bkw_star"]["samples_full_k"]

    b_unit = "bit" if b == 1 else "bity"

    n_prime_txt = (
        f"≈ {theory['bkw_star']['n_prime_per_bit']:.1f} na bit "
        f"({theory['bkw_star']['n_prime_per_bit'] * b:.1f} na blok)"
        if theory["bkw_star"]["n_prime_per_bit"] != float("inf")
        else "∞"
    )

    rows = [
        {
            "Vlastnosť": "Ako pracuje so vzorkami",
            "Pôvodný BKW (2000)": "Veľa malých behov (bez recyklácie)",
            "BKW* (2016)": "Jeden veľký beh na blok (s recykláciou)",
            "Rozdiel": "BKW* využije tie isté vzorky naraz pre celý blok",
        },
        {
            "Vlastnosť": "Čo získa z jedného behu",
            "Pôvodný BKW (2000)": "Iba 1 hlas pre 1. bit (s₁)",
            "BKW* (2016)": f"Celý 1. blok naraz ({b} {b_unit})",
            "Rozdiel": (
                f"BKW* odhalí {b}× viac bitov naraz"
                if b > 1
                else "Obaja riešia 1 bit naraz"
            ),
        },
        {
            "Vlastnosť": "Veľkosť dávky na 1 beh",
            "Pôvodný BKW (2000)": f"Min. {m_bkw_min:,} vzoriek",
            "BKW* (2016)": f"{_fmt_int(star_1blk)} vzoriek",
            "Rozdiel": "BKW robí veľa malých behov, BKW* jeden veľký",
        },
        {
            "Vlastnosť": "Strata na pivoty",
            "Pôvodný BKW (2000)": f"Max. {theory['pivot_loss_once']:,} v každom behu",
            "BKW* (2016)": f"Max. {theory['pivot_loss_once']:,} iba raz za blok",
            "Rozdiel": "V BKW sa táto strata opakuje v každom behu",
        },
        {
            "Vlastnosť": "Bias po redukcii (δ')",
            "Pôvodný BKW (2000)": f"{theory['delta_final']:.4e}",
            "BKW* (2016)": f"{theory['delta_final']:.4e}",
            "Rozdiel": f"Rovnaký (súčet {theory['w_acc']} rovníc, úspech {theory['p_success_eq']*100:.1f} %)",
        },
        {
            "Vlastnosť": "Koľko hlasov potrebuje",
            "Pôvodný BKW (2000)": f"{_fmt_int(theory['bkw']['n_votes'])} hlasov (pre 1 bit)",
            "BKW* (2016)": n_prime_txt,
            "Rozdiel": "Pôvodný BKW ostatné vektory na konci zahodí",
        },
        {
            "Vlastnosť": "Vzorky z orákula na 1 bit",
            "Pôvodný BKW (2000)": _fmt_int(bkw_1bit),
            "BKW* (2016)": (
                f"{_fmt_int(star_1blk)} (získa rovno {b} {b_unit})"
                if b > 1
                else _fmt_int(star_1blk)
            ),
            "Rozdiel": _fmt_ratio(bkw_1bit, star_1blk),
        },
        {
            "Vlastnosť": f"Vzorky z orákula na 1 blok ({b} {b_unit})",
            "Pôvodný BKW (2000)": _fmt_int(bkw_1blk),
            "BKW* (2016)": _fmt_int(star_1blk),
            "Rozdiel": _fmt_ratio(bkw_1blk, star_1blk),
        },
        {
            "Vlastnosť": f"Vzorky z orákula pre celý kľúč (k = {k})",
            "Pôvodný BKW (2000)": _fmt_int(bkw_full),
            "BKW* (2016)": _fmt_int(star_full),
            "Rozdiel": _fmt_ratio(bkw_full, star_full),
        },
        {
            "Vlastnosť": "Nároky na pamäť (RAM)",
            "Pôvodný BKW (2000)": f"Nízke ({m_bkw_min:,} riadkov naraz)",
            "BKW* (2016)": f"Vyššie ({_fmt_int(star_1blk)} riadkov naraz)",
            "Rozdiel": "BKW* šetrí dopyty na orákulum za cenu väčšej RAM",
        },
    ]

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Použité vzorce"):
        st.markdown(
            f"""
            Pre nastavenie $a = {a}$, $b = {b}$, $k = {k}$, šum $\\tau = {tau:.2f}$ ($\\delta = 1 - 2\\tau = {theory['delta']:.2f}$), $\\delta' = \\delta^{{2^{{a-1}}}} = {theory['delta_final']:.4e}$ a $\\theta = {theta:.3f}$:

            1. **Pôvodný BKW (2000):**
               Každý beh potrebuje $M = a \\cdot 2^b$ vzoriek a s pravdepodobnosťou $1 - 1/e \\approx 63{{,}}2\\,\\%$ nájde $e_1$:
               $$n_{{\\text{{1 bit}}}} = \\left\\lceil \\frac{{2\\ln(1/\\theta)}}{{(\\delta')^2}} \\right\\rceil \\cdot \\frac{{a \\cdot 2^b}}{{1 - 1/e}}, \\qquad n_{{\\text{{celé }}k}} = k \\cdot n_{{\\text{{1 bit}}}}$$

            2. **BKW\\* (2016, Theorem 4):**
               Všetky vzorky sa spracujú naraz v jednom behu a hlasujú za všetkých $b$ bitov bloku:
               $$n_{{\\text{{1 blok}}}} = 2^{{b+1}} \\delta^{{-2^a}} \\ln\\left(\\frac{{b}}{{\\theta}}\\right) + (a - 1)2^b, \\qquad n_{{\\text{{celé }}k}} = a \\cdot n_{{\\text{{1 blok}}}}$$
            """
        )

    # --------------------------------------------------------------------------
    # SEKCIA 2: GRAFY TEORETICKEJ SPOTREBY Z ORÁKULA
    # --------------------------------------------------------------------------
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        if bkw_1blk != float("inf") and star_1blk != float("inf"):
            fig_bar = go.Figure()
            cats = [f"1 blok ({b} {b_unit})", f"Celý kľúč ({k} bitov)"]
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
            fig_bar.update_layout(
                barmode="group",
                title="Koľko vzoriek z orákula potrebujú",
                yaxis_title="Počet vzoriek",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning(
                "Pri tomto šume a počte blokov je bias príliš malý na výpočet."
            )

    with g_col2:
        taus = np.linspace(0.02, 0.35, 34)
        y_bkw, y_star, valid_taus = [], [], []
        for t_val in taus:
            th = compute_bkw_vs_bkw_star_theory(k, a, b, float(t_val), theta)
            if th["bkw"]["samples_full_k"] != float("inf"):
                valid_taus.append(float(t_val))
                y_bkw.append(th["bkw"]["samples_full_k"])
                y_star.append(th["bkw_star"]["samples_full_k"])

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
            fig_curve.add_vline(
                x=tau,
                line_dash="dash",
                line_color="gray",
                annotation_text=f"τ = {tau:.2f}",
            )
            fig_curve.update_layout(
                title=f"Ako rastie spotreba pri vyššom šume (k = {k})",
                xaxis_title="Pravdepodobnosť chyby (τ)",
                yaxis_title="Vzorky pre celý kľúč (log škála)",
                yaxis_type="log",
                height=340,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_curve, use_container_width=True)

    st.divider()

    # --------------------------------------------------------------------------
    # SEKCIA 3: ŽIVÁ POROVNÁVACIA SIMULÁCIA NA ROVNAKOM ROZPOČTE VZORIEK
    # --------------------------------------------------------------------------
    st.subheader(f"2. Porovnanie v praxi (n = {n_sim:,} vzoriek)")
    st.caption(
        f"Oba algoritmy dostanú presne rovnakých {n_sim:,} vzoriek z orákula: "
        f"Pôvodný BKW ich rozdelí na {n_sim // m_bkw_min} malých behov po {m_bkw_min} vzoriek (háda len 1. bit s₁), "
        f"zatiaľ čo BKW* ich spracuje naraz pre celý {b}-bitový blok."
    )

    sim = simulate_bkw_and_bkw_star(a, b, int(n_sim), tau, int(seed))
    true_blk = sim["c_true_block"].tolist()
    bkw_s1_str = (
        str(sim["bkw"]["guessed_s1"]) if sim["bkw"]["guessed_s1"] != -1 else "—"
    )

    sim_table = [
        {
            "Algoritmus": f"Pôvodný BKW ({sim['bkw']['n_runs']} behov × {sim['bkw']['m_per_run']})",
            "Čo háda": "1. bit (s₁)",
            "Správna hodnota": str(true_blk[0]),
            "Odhad": bkw_s1_str,
            "Stav": "✅ Správne" if sim["bkw"]["s1_correct"] else "❌ Chyba",
            "Hlasy pre s₁": f"{sim['bkw']['votes_s1']:,}",
            "Hlasy spolu": f"{sim['bkw']['votes_s1']:,}",
            "Čas": f"{sim['bkw']['time_ms']:.2f} ms",
        },
        {
            "Algoritmus": f"BKW* (1 beh so {n_sim:,} vzorkami)",
            "Čo háda": f"Celý 1. blok ({b} {b_unit})",
            "Správna hodnota": str(true_blk),
            "Odhad": str(sim["bkw_star"]["recovered"]),
            "Stav": (
                "✅ Celý blok správne"
                if sim["bkw_star"]["block_correct"]
                else f"⚠️ {sim['bkw_star']['correct_bits']}/{b} správne"
            ),
            "Hlasy pre s₁": f"{sim['bkw_star']['votes_s1']:,}",
            "Hlasy spolu": f"{sim['bkw_star']['used_samples']:,}",
            "Čas": f"{sim['bkw_star']['time_ms']:.2f} ms",
        },
    ]

    st.dataframe(pd.DataFrame(sim_table), use_container_width=True, hide_index=True)

    fig_sim = go.Figure()
    sim_cats = [
        "Hlasy pre 1. bit (s₁)",
        f"Hlasy spolu (celý {b}-bitový blok)",
    ]
    fig_sim.add_trace(
        go.Bar(
            name="Pôvodný BKW (2000)",
            x=sim_cats,
            y=[sim["bkw"]["votes_s1"], sim["bkw"]["votes_s1"]],
            marker_color="#ff7f0e",
            text=[f"{sim['bkw']['votes_s1']:,}", f"{sim['bkw']['votes_s1']:,}"],
            textposition="auto",
        )
    )
    fig_sim.add_trace(
        go.Bar(
            name="BKW* (2016)",
            x=sim_cats,
            y=[sim["bkw_star"]["votes_s1"], sim["bkw_star"]["used_samples"]],
            marker_color="#1f77b4",
            text=[
                f"{sim['bkw_star']['votes_s1']:,}",
                f"{sim['bkw_star']['used_samples']:,}",
            ],
            textposition="auto",
        )
    )
    fig_sim.update_layout(
        barmode="group",
        title=f"Koľko hlasov získali z {n_sim:,} vzoriek",
        yaxis_title="Počet hlasov",
        height=310,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_sim, use_container_width=True)

    st.divider()

    # --------------------------------------------------------------------------
    # SEKCIA 4: ŠKÁLOVANIE NA KRYPTOGRAFICKÉ PARAMETRE (LOG2 ŠKÁLA)
    # --------------------------------------------------------------------------
    st.subheader("3. Veľké kryptografické kľúče (rádovo 2ˣ)")
    st.caption(
        "Pre veľké kľúče (napr. LPN-128 alebo LPN-512) automaticky nájde najlepšie rozdelenie (a, b), "
        "pri ktorom treba najmenej vzoriek z orákula."
    )

    c_big1, c_big2, c_big3 = st.columns(3)
    with c_big1:
        k_big = st.selectbox(
            "Dĺžka kľúča (k)",
            [64, 128, 256, 512],
            index=1,
            key="cmp_k_big",
        )
    with c_big2:
        tau_big = st.selectbox(
            "Pravdepodobnosť chyby (τ)",
            [0.05, 0.125, 0.25],
            index=1,
            key="cmp_tau_big",
        )
    with c_big3:
        theta_big = st.selectbox(
            "Riziko zlyhania (θ)",
            [0.05, 0.10, 0.333],
            index=0,
            key="cmp_theta_big",
        )

    opt = optimize_large_k(int(k_big), float(tau_big), float(theta_big))
    diff_bits = opt["bkw"]["log2_n"] - opt["bkw_star"]["log2_n"]

    big_rows = [
        {
            "Algoritmus": "Pôvodný BKW (2000)",
            "Najlepšie (a, b)": f"a = {opt['bkw']['a']}, b = {opt['bkw']['b']}",
            "Potrebné vzorky": f"2^{opt['bkw']['log2_n']:.2f}",
            "Úspora": "Základ (bez recyklácie)",
        },
        {
            "Algoritmus": "BKW* (2016)",
            "Najlepšie (a, b)": f"a = {opt['bkw_star']['a']}, b = {opt['bkw_star']['b']}",
            "Potrebné vzorky": f"2^{opt['bkw_star']['log2_n']:.2f}",
            "Úspora": f"Menej o {diff_bits:.2f} v exponente (cca {2**diff_bits:,.0f}× menej vzoriek)",
        },
    ]
    st.dataframe(pd.DataFrame(big_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render()