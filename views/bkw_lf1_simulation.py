import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def compute_lf1_theory(
    k: int, a: int, b: int, tau: float, theta: float = 1.0 / 3.0
):
    """
    Výpočet teoretických hodnôt pre algoritmus LF1 podľa Bogos et al. (2016):
    - Sekcia 2.2.2 (Algoritmus 2)
    - Sekcia 3.2 a Veta 5 (Theorem 5)
    - Porovnanie s pôvodným odhadom Levieil-Fouque (Theorem 2)
    """
    delta = 1.0 - 2.0 * tau
    accumulated_eqs = 2 ** (a - 1)
    reduced_bias = delta**accumulated_eqs
    p_success_single = 0.5 * (1.0 + reduced_bias)

    # Veta 5 (Bogos et al., 2016):
    # n' = 8 * ln(2^b / theta) * delta'^(-2) = 8 * ln(2^b / theta) * delta^(-2^a)
    term_solve = 8.0 * np.log((2**b) / theta) * (delta ** (-(2**a)))
    term_discard = (a - 1) * (2**b)
    n_theor_bogos = int(np.ceil(term_solve + term_discard))

    # Pôvodný odhad Levieil & Fouque (Veta 2 v článku):
    # n = (8b + 200) * delta^(-2^a) + (a - 1) * 2^b
    term_lf_solve = (8.0 * b + 200.0) * (delta ** (-(2**a)))
    n_theor_lf = int(np.ceil(term_lf_solve + term_discard))

    # Počet zostávajúcich rovníc po redukcii pri teoretickom n
    n_prime_expected = max(0.0, n_theor_bogos - term_discard)

    return {
        "delta": delta,
        "accumulated_eqs": accumulated_eqs,
        "reduced_bias": reduced_bias,
        "p_success_single": p_success_single,
        "term_solve": term_solve,
        "term_discard": term_discard,
        "n_theor_bogos": n_theor_bogos,
        "n_theor_lf": n_theor_lf,
        "n_prime_expected": n_prime_expected,
    }


def fast_walsh_hadamard_transform(f_values: np.ndarray) -> np.ndarray:
    """
    Rýchla Walshova-Hadamardova transformácia (FWHT) v čase O(b * 2^b).
    Počíta: f_hat(nu) = sum_x (-1)^<nu, x> * f(x).
    """
    f_hat = f_values.astype(np.int64).copy()
    size = len(f_hat)
    h = 1
    while h < size:
        for i in range(0, size, h * 2):
            for j in range(i, i + h):
                u = f_hat[j]
                v = f_hat[j + h]
                f_hat[j] = u + v
                f_hat[j + h] = u - v
        h *= 2
    return f_hat


def execute_lf1_with_lineage(s_true, a, b, n_samples, tau, seed):
    """
    Simulácia algoritmu LF1 podľa Algoritmu 2 (Bogos et al., 2016):
    1. Redukčná fáza: rovnaká ako v BKW*, v a - 1 krokoch vynuluje bloky mimo prvých b bitov.
    2. Riešiaca fáza: nezahadzuje žiadne zostávajúce rovnice, zostaví funkciu f(x),
       aplikuje FWHT a vyberie blok s najvyššou hodnotou f_hat(nu).
    """
    np.random.seed(seed)
    k = a * b

    X_0 = np.random.randint(0, 2, size=(n_samples, k))
    e_0 = (np.random.rand(n_samples) < tau).astype(int)
    c_noisy_0 = (X_0 @ s_true + e_0) % 2
    lineage_0 = [[i] for i in range(n_samples)]

    history = [
        {
            "step": 0,
            "sample_type": "Východiskové rovnice od orákula",
            "X": X_0.copy(),
            "c_noisy": c_noisy_0.copy(),
            "e": e_0.copy(),
            "lineage": lineage_0,
            "classes_info": [],
            "operations_log": [],
            "pivots_discarded": 0,
        }
    ]

    X_curr = X_0.copy()
    c_curr = c_noisy_0.copy()
    e_curr = e_0.copy()
    lineage_curr = lineage_0

    # --- 1. Redukčná fáza (kroky 3 až 10 v Algoritme 2) ---
    for step in range(1, a):
        target_block = a - step
        start_col = target_block * b
        end_col = (target_block + 1) * b

        partitions = {}
        for row_idx in range(len(X_curr)):
            pattern = tuple(X_curr[row_idx, start_col:end_col].tolist())
            partitions.setdefault(pattern, []).append(row_idx)

        X_next, c_next, e_next, lineage_next = [], [], [], []
        operations_log = []
        classes_info = []
        pivots_discarded = 0

        for pattern, indices in partitions.items():
            classes_info.append(
                {
                    "Vzor v bloku": "".join(map(str, pattern)),
                    "Počet riadkov": len(indices),
                    "Vzniknuté riadky": max(0, len(indices) - 1),
                }
            )

            if len(indices) >= 2:
                # Vyberieme reprezentatívny vektor (pivot) a pripočítame ho k ostatným
                pivot_idx = indices[0]
                pivots_discarded += 1

                for other_idx in indices[1:]:
                    res_vec = (X_curr[other_idx] ^ X_curr[pivot_idx]).tolist()
                    res_c = int(c_curr[other_idx] ^ c_curr[pivot_idx])
                    res_e = int(e_curr[other_idx] ^ e_curr[pivot_idx])
                    res_lin = lineage_curr[other_idx] + lineage_curr[pivot_idx]

                    X_next.append(res_vec)
                    c_next.append(res_c)
                    e_next.append(res_e)
                    lineage_next.append(res_lin)

                    if len(operations_log) < 50:
                        operations_log.append(
                            {
                                "Vzor v bloku": "".join(map(str, pattern)),
                                "Reprezentant (#)": pivot_idx,
                                "Riadok (#)": other_idx,
                                "Chyba reprezentanta": int(e_curr[pivot_idx]),
                                "Chyba riadku": int(e_curr[other_idx]),
                                "Výsledná chyba": res_e,
                                "Výsledný vektor": "".join(map(str, res_vec)),
                            }
                        )
            elif len(indices) == 1:
                pivots_discarded += 1

        if not X_next:
            X_curr = np.empty((0, k), dtype=int)
            c_curr = np.empty((0,), dtype=int)
            e_curr = np.empty((0,), dtype=int)
            lineage_curr = []
            history.append(
                {
                    "step": step,
                    "sample_type": f"Krok {step} (vynulovaný blok {target_block + 1})",
                    "X": X_curr.copy(),
                    "c_noisy": c_curr.copy(),
                    "e": e_curr.copy(),
                    "lineage": lineage_curr,
                    "classes_info": classes_info,
                    "operations_log": operations_log,
                    "pivots_discarded": pivots_discarded,
                }
            )
            break

        X_curr = np.array(X_next, dtype=int)
        c_curr = np.array(c_next, dtype=int)
        e_curr = np.array(e_next, dtype=int)
        lineage_curr = lineage_next

        history.append(
            {
                "step": step,
                "sample_type": f"Krok {step} (vynulovaný blok {target_block + 1})",
                "X": X_curr.copy(),
                "c_noisy": c_curr.copy(),
                "e": e_curr.copy(),
                "lineage": lineage_curr,
                "classes_info": classes_info,
                "operations_log": operations_log,
                "pivots_discarded": pivots_discarded,
            }
        )

    # --- 2. Riešiaca fáza: Walshova-Hadamardova transformácia (kroky 11 až 13) ---
    num_candidates = 1 << b
    n_prime_actual = len(X_curr)
    powers = 1 << np.arange(b - 1, -1, -1)

    f_counts = np.zeros(num_candidates, dtype=np.int64)
    f_plus = np.zeros(num_candidates, dtype=np.int64)
    f_minus = np.zeros(num_candidates, dtype=np.int64)
    pattern_rows_map = {x: [] for x in range(num_candidates)}

    if n_prime_actual > 0:
        x_indices = (X_curr[:, :b] @ powers).astype(int)
        for row_idx, x_idx in enumerate(x_indices):
            pattern_rows_map[x_idx].append(row_idx)
            if c_curr[row_idx] == 0:
                f_counts[x_idx] += 1
                f_plus[x_idx] += 1
            else:
                f_counts[x_idx] -= 1
                f_minus[x_idx] += 1

    f_hat = fast_walsh_hadamard_transform(f_counts)

    if n_prime_actual > 0:
        best_nu = int(np.argmax(f_hat))
        recovered_block = [(best_nu >> (b - 1 - j)) & 1 for j in range(b)]
    else:
        best_nu = -1
        recovered_block = [-1] * b

    true_block = s_true[:b].tolist()
    true_nu = int(s_true[:b] @ powers)
    block_correct = recovered_block == true_block

    # Tabuľka kandidátov nu a ich skóre f_hat(nu)
    # V článku platí: f_hat(nu) = n' - 2 * HW(A' * nu^T + c')
    candidates_table = []
    for nu in range(num_candidates):
        nu_bits = [(nu >> (b - 1 - j)) & 1 for j in range(b)]
        nu_str = "".join(map(str, nu_bits))
        score = int(f_hat[nu])
        implied_hw = (n_prime_actual - score) // 2 if n_prime_actual > 0 else 0

        if nu == best_nu and nu == true_nu:
            status = "Víťaz (správny blok)"
        elif nu == best_nu:
            status = "Víťaz (chybný odhad)"
        elif nu == true_nu:
            status = "Skutočný blok"
        else:
            status = "—"

        candidates_table.append(
            {
                "Kandidát (ν)": nu_str,
                "Skóre f̂(ν)": score,
                "Odhadovaný počet chýb": implied_hw,
                "Stav": status,
            }
        )

    # Tabuľka pre funkciu f(x)
    f_table = []
    for x in range(num_candidates):
        x_str = format(x, f"0{b}b")
        f_table.append(
            {
                "Vzor prvých b bitov (x)": x_str,
                "Počet rovníc": int(f_plus[x] + f_minus[x]),
                "c' = 0 (+1)": int(f_plus[x]),
                "c' = 1 (-1)": int(f_minus[x]),
                "Hodnota f(x)": int(f_counts[x]),
            }
        )

    return {
        "history": history,
        "f_counts": f_counts,
        "f_hat": f_hat,
        "f_table": f_table,
        "candidates_table": candidates_table,
        "recovered_block": recovered_block,
        "best_nu": best_nu,
        "true_nu": true_nu,
        "block_correct": block_correct,
        "remaining_samples": n_prime_actual,
        "pattern_rows_map": pattern_rows_map,
        "true_noise_weight": int(np.sum(e_curr)) if n_prime_actual > 0 else 0,
    }


def render():
    st.header("Algoritmus LF1 (Levieil – Fouque 1)")
    st.caption(
        "Interaktívna ukážka algoritmu LF1 podľa Levieila, Fouqueho a Bogos et al. (2016). "
        "Na rozdiel od BKW* sa na konci redukcie žiadne rovnice nezahadzujú – všetky zostávajúce vzorky "
        "sa použijú naraz a celý b-bitový blok kľúča sa odhalí pomocou rýchlej Walshovej-Hadamardovej transformácie."
    )

    st.markdown(
        """
        <style>
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1.5px solid #ffffff !important;
            border-radius: 10px !important;
            background-color: transparent !important;
            padding: 10px !important;
        }
        div[data-testid="stElementContainer"]:has(.error-metric-marker),
        div.element-container:has(.error-metric-marker) {
            display: none !important;
        }
        div[data-testid="stColumn"]:has(.error-metric-marker) div[data-testid="stMetric"],
        div[data-testid="column"]:has(.error-metric-marker) div[data-testid="stMetric"] {
            border: 1.5px solid #ff4b4b !important;
            border-radius: 10px !important;
            background-color: rgba(255, 75, 75, 0.10) !important;
            padding: 10px 14px !important;
        }
        div[data-testid="stColumn"]:has(.error-metric-marker) div[data-testid="stMetricDelta"],
        div[data-testid="column"]:has(.error-metric-marker) div[data-testid="stMetricDelta"] {
            color: #ff4b4b !important;
            background-color: rgba(255, 75, 75, 0.18) !important;
            border-radius: 6px !important;
            width: fit-content !important;
        }
        div[data-testid="stColumn"]:has(.error-metric-marker) div[data-testid="stMetricDelta"] > div,
        div[data-testid="column"]:has(.error-metric-marker) div[data-testid="stMetricDelta"] > div {
            color: #ff4b4b !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            overflow-wrap: anywhere !important;
            line-height: 1.2 !important;
            font-size: clamp(1.15rem, 1.6vw, 1.85rem) !important;
        }
        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] > div {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }
        div[data-testid="stWidgetLabel"] {
            align-items: flex-start !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([3, 1])

    with left_col:
        r1_c1, r1_c2, r1_c3 = st.columns(3)
        r2_c1, r2_c2, r2_c3 = st.columns(3)

    with r1_c1:
        a = st.number_input(
            "Počet blokov (a)",
            min_value=2,
            max_value=6,
            value=3,
            help="Na koľko blokov rozdelíme tajný kľúč. Redukčná fáza odstráni ostatné stĺpce v a - 1 krokoch.",
        )
    with r2_c1:
        b = st.number_input(
            "Šírka bloku (b)",
            min_value=1,
            max_value=6,
            value=3,
            help="Počet bitov v jednom bloku. Po redukcii hľadáme naraz všetkých 2^b možností tohto bloku.",
        )
        k = int(a * b)
        st.caption(f"Celková dĺžka kľúča: **k = {k} bitov** ($2^b = {2**b}$ kandidátov)")

    rec_loss = int((a - 1) * (2**b))

    with r1_c3:
        tau = st.slider(
            "Miera šumu (τ)  \n\u00A0",
            min_value=0.01,
            max_value=0.45,
            value=0.10,
            step=0.01,
            help=(
                "Pravdepodobnosť chyby v rovnici od orákula (d ← Ber_τ). "
                "Čím je šum τ bližšie k 0.5, tým slabší je signál a potrebujeme viac rovníc."
            ),
        )
    with r2_c3:
        theta = st.selectbox(
            "Povolené riziko chyby bloku (θ)",
            [0.10, 0.20, 0.333, 0.50, 0.05],
            index=2,
            help=(
                "Najväčšia povolená pravdepodobnosť, že sa pri prvom bloku pomýlime. "
                "V článku sa pre prvý blok volí θ = 1/3, aby sa celý kľúč podarilo nájsť s úspešnosťou vyše 50 %."
            ),
        )

    theory = compute_lf1_theory(k, a, b, tau, theta)
    n_bogos = theory["n_theor_bogos"]
    n_lf = theory["n_theor_lf"]

    with r1_c2:
        n_input_default = min(max(n_bogos, 150), 50000)
        n_samples = st.number_input(
            "Počiatočné vzorky z orákula (n)",
            min_value=int(rec_loss + 20),
            max_value=200000,
            value=int(n_input_default),
            step=50,
            help=(
                "Počet rovníc získaných na začiatku od orákula.\n\n"
                f"**Prečo sa počas redukcie stratí najviac {rec_loss} vzoriek:**\n"
                f"1. Každý z {a - 1} odstraňovaných blokov má šírku b = {b} bitov, čo dáva najviac 2^{b} = {2**b} skupín.\n"
                f"2. V každej neprázdnej skupine sa 1 reprezentant (pivot) sčíta s ostatnými a potom sa zahodí.\n"
                f"3. Spolu tak v najhoršom prípade príde o ({a - 1}) · {2**b} = {rec_loss} vzoriek.\n\n"
                "Všetky zvyšné rovnice (n') prejdú priamo do Walshovej-Hadamardovej transformácie."
            ),
        )
    with r2_c2:
        seed = st.number_input(
            "Seed simulácie",
            min_value=1,
            max_value=99999,
            value=40,
            help="Počiatočná hodnota pre náhodné generovanie kľúča, rovníc a šumu.",
        )

    with right_col:
        with st.container(border=True):
            st.metric(
                label="Potrebné vzorky z orákula (n)",
                value=f"{n_bogos:,}",
                delta=f"platí aj pre celý kľúč (Sekcia 3)",
                delta_color="normal",
                help=(
                    "Minimálny počet počiatočných rovníc podľa Vety 5 (Bogos et al., 2016) na nájdenie "
                    "prvého bloku s rizikom zlyhania najviac θ. Podľa Sekcie 3 sa pre zvyšné bloky kľúča "
                    "použijú tie isté pôvodné rovnice po spätnej substitúcii, takže celkový počet vzoriek je n = n₁."
                ),
            )

            st.caption("   ")

            detail_box = (
                st.popover("Ako sa to vyrátalo?", use_container_width=True)
                if hasattr(st, "popover")
                else st.expander("Ako sa to vyrátalo?", expanded=False)
            )

            with detail_box:
                st.markdown(
                    f"""
                    **Postup výpočtu podľa Vety 5 (Bogos et al., 2016):**

                    1. **Sčítavanie rovníc v redukcii:**
                       Po $a - 1 = {a - 1}$ krokoch vznikne každá nová rovnica sčítaním $w = 2^{{a-1}} = {theory['accumulated_eqs']}$ pôvodných rovníc.

                    2. **Zoslabenie signálu (Lemma 2):**
                       Počiatočná výhoda oproti náhode je $\\delta = 1 - 2\\tau = {theory['delta']:.3f}$. Po sčítaní klesne na:
                       $$\\delta' = \\delta^{{2^{{a-1}}}} = ({theory['delta']:.3f})^{{{theory['accumulated_eqs']}}} = \\mathbf{{{theory['reduced_bias']:.4e}}}$$
                       *(Jedna zredukovaná rovnica má správny výsledok bez šumu s pravdepodobnosťou **{theory['p_success_single'] * 100:.2f} %**).*

                    3. **Potrebné rovnice po redukcii ($n'$):**
                       Na odlíšenie správneho $b$-bitového bloku od zvyšných $2^b - 1$ nesprávnych možností (cez Hoeffdingovu nerovnosť) potrebujeme:
                       $$n' = 8 \\ln\\left(\\frac{{2^b}}{{\\theta}}\\right) \\delta^{{-2^a}} \\approx \\mathbf{{{int(np.ceil(theory['term_solve'])):,}\\text{{ rovníc}}}}$$

                    4. **Pripčítanie straty pri zlučovaní:**
                       V $a - 1$ krokoch zahodíme najviac $(a - 1)2^b = {int(theory['term_discard'])}$ reprezentantov:
                       $$n = n' + (a - 1)2^b = {int(np.ceil(theory['term_solve'])):,} + {int(theory['term_discard'])} = \\mathbf{{{n_bogos:,}\\text{{ vzoriek}}}}$$

                    5. **Porovnanie s pôvodným článkom Levieila a Fouqueho (Veta 2):**
                       Starší teoretický vzorec $(8b + 200)\\delta^{{-2^a}} + (a-1)2^b$ by vyžadoval **{n_lf:,}** vzoriek.
                    """
                )

    np.random.seed(seed)
    s_true = np.random.randint(0, 2, size=k)
    sim_result = execute_lf1_with_lineage(s_true, a, b, n_samples, tau, seed)

    st.divider()

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric(
            "Skutočný kľúč s",
            f"{s_true.tolist()}",
            f"1. blok s₁..s_{b} = {s_true[:b].tolist()}",
            help="Náhodný tajný kľúč s vygenerovaný orákulom.",
        )
    with m2:
        is_ok = sim_result["block_correct"]
        if not is_ok:
            st.markdown('<span class="error-metric-marker"></span>', unsafe_allow_html=True)
        st.metric(
            "Odhadnutý 1. blok",
            f"{sim_result['recovered_block']}",
            "Celý blok správne" if is_ok else "Chyba v bloku",
            delta_color="normal" if is_ok else "inverse",
            help="Blok vybraný ako maximum Walshovej-Hadamardovej transformácie f̂(ν).",
        )
    with m3:
        st.metric(
            "Zostávajúce rovnice (n')",
            f"{sim_result['remaining_samples']:,}",
            f"Zahodených pivotov: {n_samples - sim_result['remaining_samples']:,}",
            help="Všetky rovnice po redukcii – LF1 ich na rozdiel od BKW* všetky využije pri riešení.",
        )
    with m4:
        n_prime_actual = sim_result["remaining_samples"]
        if n_prime_actual > 0:
            max_score = int(sim_result["f_hat"][sim_result["best_nu"]])
            true_score = int(sim_result["f_hat"][sim_result["true_nu"]])
            expected_score = n_prime_actual * theory["reduced_bias"]
            score_delta = (
                f"Skutočný: {true_score} | Očakávané: {expected_score:.1f}"
            )
        else:
            max_score = 0
            score_delta = "Žiadne zostávajúce rovnice"
        st.metric(
            "Najvyššie skóre f̂(ν)",
            f"{max_score:,}",
            score_delta,
            help="Najvyššia hodnota vo Walshovej-Hadamardovej transformácii. Pre správny blok platí f̂(s) = n' - 2·HW(d') s očakávanou hodnotou n'·δ'.",
        )
    with m5:
        if n_prime_actual > 0:
            empirical_error_bound = (2**b) * np.exp(
                -n_prime_actual * (theory["reduced_bias"] ** 2) / 8.0
            )
        else:
            empirical_error_bound = 1.0
        st.metric(
            "Hoeffdingov odhad chyby",
            f"{empirical_error_bound:.4e}",
            f"Cieľová θ = {theta:.3f}",
            help="Horný odhad pravdepodobnosti zlyhania na jednom bloku podľa Sekcie 3.2: 2^b · exp(-n' · (δ')² / 8).",
        )

    with st.expander(
        "Teoretický rozbor a vzorce z literatúry (kliknite pre zobrazenie)",
        expanded=False,
    ):
        st.markdown(
            f"""
        1. **Redukčná fáza a akumulácia šumu (Lemma 2):**
           V $a - 1 = {a - 1}$ krokoch zlúčime rovnice s rovnakými hodnotami na $b$-bitových úsekoch.
           Každá výsledná rovnica je súčtom $w = 2^{{a-1}} = {theory['accumulated_eqs']}$ pôvodných rovníc a jej bias klesne z $\\delta = 1 - 2\\tau = {theory['delta']:.3f}$ na:
           $$\\delta' = \\delta^{{2^{{a-1}}}} = {theory['reduced_bias']:.4e}$$

        2. **Zostavenie tabuľky $f(x)$ a Walshova-Hadamardova transformácia (Algoritmus 2):**
           Zo všetkých $n' = n - (a - 1)2^b$ zostávajúcich rovníc vytvoríme pre každý $b$-bitový vzor $x \\in \\{{0, 1\\}}^b$ súčet:
           $$f(x) = \\sum_{{(v, c) \\in V}} \\mathbf{{1}}_{{v_{{1\\dots b}} = x}} (-1)^c$$
           Následne vypočítame Walshovu-Hadamardovu transformáciu:
           $$\\hat{{f}}(\\nu) = \\sum_{{x \\in \\{{0,1\\}}^b}} (-1)^{{\\langle \\nu, x \\rangle}} f(x) = n' - 2 \\cdot HW\\left(A'\\nu^T + c'\\right)$$
           Pre skutočnú časť kľúča $s$ platí $\\hat{{f}}(s) = n' - 2 \\cdot HW(d')$ s očakávanou hodnotou $E[\\hat{{f}}(s)] = n' \\delta'$. Blok odhadneme ako $\\arg\\max_\\nu \\hat{{f}}(\\nu)$.

        3. **Hoeffdingov odhad chyby a počet vzoriek (Sekcia 3.2, Veta 5):**
           Pravdepodobnosť, že niektorý z $2^b - 1$ nesprávnych kandidátov získa väčšie skóre než skutočný blok, je ohraničená:
           $$\\Pr[\\text{{chyba na jednom bloku}}] \\le 2^b e^{{-\\frac{{n'(\\delta')^2}}{{8}}}}$$
           Po položení tejto hranice rovnej $\\theta$ dostávame celkový potrebný počet vzoriek z orákula:
           $$n = 8 \\ln\\left(\\frac{{2^b}}{{\\theta}}\\right) \\delta^{{-2^a}} + (a - 1)2^b = \\mathbf{{{n_bogos:,}\\text{{ vzoriek}}}}$$

        4. **Časová a pamäťová zložitosť (Veta 5):**
           $$t = \\mathcal{{O}}(kan + b2^b), \\qquad m = kn + b2^b$$
        """
        )

    st.divider()

    # --- Sekcia 1: Riešiaca fáza ---
    st.subheader(f"1. Riešiaca fáza: výber najlepšieho {b}-bitového bloku (FWHT)")
    st.caption(
        "Rýchla Walshova-Hadamardova transformácia naraz ohodnotí všetky možné b-bitové bloky ν. "
        "Najvyššie skóre f̂(ν) zodpovedá najnižšiemu počtu chýb v šume."
    )

    if n_prime_actual > 0:
        cand_df = pd.DataFrame(sim_result["candidates_table"])

        # Graf skóre f_hat(nu) pre všetkých 2^b kandidátov
        colors = []
        for nu in range(1 << b):
            if nu == sim_result["best_nu"] and nu == sim_result["true_nu"]:
                colors.append("#2ca02c")  # Zelená: správny víťaz
            elif nu == sim_result["best_nu"]:
                colors.append("#ff4b4b")  # Červená: chybný víťaz
            elif nu == sim_result["true_nu"]:
                colors.append("#ff7f0e")  # Oranžová: skutočný blok (prehral)
            else:
                colors.append("#1f77b4")  # Modrá: ostatní kandidáti

        fig_wht = go.Figure(
            data=[
                go.Bar(
                    x=cand_df["Kandidát (ν)"],
                    y=cand_df["Skóre f̂(ν)"],
                    marker_color=colors,
                    text=cand_df["Skóre f̂(ν)"],
                    textposition="outside",
                )
            ]
        )
        expected_val = n_prime_actual * theory["reduced_bias"]
        fig_wht.add_hline(
            y=expected_val,
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"Očakávané skóre n'·δ' = {expected_val:.1f}",
            annotation_position="top right",
        )
        fig_wht.update_layout(
            title="Skóre f̂(ν) pre jednotlivé možnosti bloku ν",
            xaxis_title="Možný blok ν (binárne)",
            yaxis_title="Skóre f̂(ν)",
            height=340,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_wht, use_container_width=True)

        col_cand, col_fx = st.columns(2)
        with col_cand:
            st.markdown("##### Rebríček kandidátov podľa skóre f̂(ν)")
            st.dataframe(
                cand_df.sort_values(by="Skóre f̂(ν)", ascending=False),
                use_container_width=True,
                hide_index=True,
                height=260,
            )
        with col_fx:
            st.markdown("##### Vstupná tabuľka f(x) zo zredukovaných rovníc")
            st.dataframe(
                pd.DataFrame(sim_result["f_table"]),
                use_container_width=True,
                hide_index=True,
                height=260,
            )
    else:
        st.warning(
            "Po redukčnej fáze nezostali žiadne rovnice (n' = 0). Skúste zvýšiť počet počiatočných vzoriek n."
        )

    st.divider()

    # --- Sekcia 2: Priebeh redukčnej fázy ---
    st.subheader("2. Priebeh redukčnej fázy krok po kroku")
    run_history = sim_result["history"]
    max_step = len(run_history) - 1

    selected_step = st.slider(
        "Zvoľte krok eliminácie:",
        min_value=0,
        max_value=max_step,
        value=max_step,
        format="Krok %d",
        help="Krok 0 sú pôvodné vzorky od orákula. Každý ďalší krok vynuluje jeden b-bitový blok.",
    )

    step_info = run_history[selected_step]
    X_mat = step_info["X"]

    st.markdown(
        f"**Aktuálny stav:** `{step_info['sample_type']}` | Počet zostávajúcich rovníc: **{len(X_mat):,}**"
    )

    col_mat, col_cls = st.columns([3, 2])

    with col_mat:
        total_rows = len(X_mat)
        if total_rows > 0:
            disp_rows = st.slider(
                "Počet riadkov zobrazených v matici:",
                min_value=1,
                max_value=min(total_rows, 100),
                value=min(total_rows, 30),
                step=1,
            )

            fig_mat = px.imshow(
                X_mat[:disp_rows, :],
                color_continuous_scale=[[0, "#ffffff"], [1, "#1f77b4"]],
                labels=dict(x="Pozícia bitu", y="Riadok", color="Hodnota"),
            )
            fig_mat.update_layout(
                coloraxis_showscale=False,
                height=max(300, 40 + disp_rows * 14),
                margin=dict(l=10, r=10, t=20, b=10),
            )

            for blk in range(1, a):
                fig_mat.add_vline(
                    x=blk * b - 0.5,
                    line_width=2,
                    line_dash="dash",
                    line_color="red",
                )
            st.plotly_chart(fig_mat, use_container_width=True)
        else:
            st.warning("V tomto kroku nezostali žiadne vektory.")

    with col_cls:
        st.markdown("##### Rozdelenie rovníc do skupín")
        if step_info["classes_info"]:
            st.dataframe(
                pd.DataFrame(step_info["classes_info"]),
                height=250,
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                f"Zahodených reprezentantov (pivotov) v tomto kroku: **{step_info['pivots_discarded']}**"
            )
        else:
            st.info("Krok 0: Východiskové rovnice pred začatím zlučovania.")

    if step_info["operations_log"]:
        st.markdown(f"##### Ukážka sčítania rovníc (XOR) v kroku {selected_step}")
        st.caption(
            "Každá nová rovnica vznikne sčítaním dvoch rovníc z rovnakej skupiny, čím sa sčítajú aj ich chyby:"
        )
        st.dataframe(
            pd.DataFrame(step_info["operations_log"]),
            height=200,
            use_container_width=True,
            hide_index=True,
        )

    if selected_step == max_step and n_prime_actual > 0:
        st.markdown("##### Z ktorých pôvodných rovníc vznikol konkrétny riadok pre f(x)")
        available_patterns = [
            x for x, rows in sim_result["pattern_rows_map"].items() if len(rows) > 0
        ]
        chosen_x = st.selectbox(
            "Vyberte vzor prvých b bitov (x):",
            options=available_patterns,
            format_func=lambda x: f"x = {format(x, f'0{b}b')} ({len(sim_result['pattern_rows_map'][x])} zredukovaných rovníc)",
        )

        sample_row_idx = sim_result["pattern_rows_map"][chosen_x][0]
        src_row_ids = step_info["lineage"][sample_row_idx]

        orig_X = run_history[0]["X"][src_row_ids]
        orig_c = run_history[0]["c_noisy"][src_row_ids]
        orig_e = run_history[0]["e"][src_row_ids]

        df_lineage = pd.DataFrame(orig_X)
        df_lineage["Označenie (c)"] = orig_c
        df_lineage["Pôvodná chyba (d)"] = orig_e
        df_lineage.index = [f"Vzorka #{idx}" for idx in src_row_ids]

        st.dataframe(df_lineage, use_container_width=True)
        st.success(
            f"Prvá rovnica so vzorom **{format(chosen_x, f'0{b}b')}** vznikla sčítaním presne **{len(src_row_ids)} pôvodných rovníc** "
            f"(teoreticky $2^{{a-1}} = {2 ** (a - 1)}$). "
            f"Výsledný šum po sčítaní: $\\sum d_i \\pmod 2 = {int(sum(orig_e) % 2)}$."
        )


if __name__ == "__main__":
    render()