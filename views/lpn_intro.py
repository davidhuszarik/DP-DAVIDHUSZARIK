import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

np.set_printoptions(threshold=np.inf, linewidth=np.inf)


@st.cache_data
def generate_lpn_instance(k_val, n_val, eta_val, seed=42):
    np.random.seed(seed)
    secret_x = np.random.randint(0, 2, size=k_val)
    matrix_G = np.random.randint(0, 2, size=(k_val, n_val))
    noise_e = (np.random.rand(n_val) < eta_val).astype(int)
    clean_z = (secret_x @ matrix_G) % 2
    noisy_z = (clean_z + noise_e) % 2
    return secret_x, matrix_G, noise_e, noisy_z, clean_z


def format_array(arr):
    return "".join(map(str, arr))


def gaussian_elimination_f2(A_in, b_in):
    A = A_in.copy() % 2
    b = b_in.copy() % 2
    rows, cols = A.shape

    steps = []
    pivot_cols = []
    r = 0

    for c in range(cols):
        if r >= rows:
            break

        pivot = -1
        for i in range(r, rows):
            if A[i, c] == 1:
                pivot = i
                break

        if pivot == -1:
            continue

        if pivot != r:
            A[[r, pivot]] = A[[pivot, r]]
            b[r], b[pivot] = b[pivot], b[r]
            steps.append(f"Zmena riadkov R_{r + 1} ↔ R_{pivot + 1}")

        pivot_cols.append((r, c))

        for i in range(rows):
            if i != r and A[i, c] == 1:
                A[i] = A[i] ^ A[r]
                b[i] = b[i] ^ b[r]
                steps.append(f"Riadková operácia: R_{i + 1} = R_{i + 1} ⊕ R_{r + 1}")

        r += 1

    x = np.zeros(cols, dtype=int)
    for row, col in reversed(pivot_cols):
        x[col] = b[row]
        for c in range(col + 1, cols):
            x[col] ^= A[row, c] & x[c]

    return x, A, b, steps


def render():
    st.header("1. Základy problému LPN (Learning Parity with Noise)")

    st.caption(
        "Interaktívny úvod do problému Learning Parity with Noise (LPN), ktorý spája "
        "lineárnu algebru nad telesom F₂ s náhodným Bernoulliho šumom. "
        "Útočník pozoruje maticu G a zašumený vektor z = xG ⊕ e a snaží sa zistiť tajný kľúč x."
    )

    st.markdown(
        """
        <style>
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
        div[data-testid="stCodeBlock"] pre {
            word-break: break-all !important;
            white-space: pre-wrap !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1.5px solid #ffffff !important;
            border-radius: 10px !important;
            background-color: transparent !important;
            padding: 10px !important;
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
        r1_c1, r1_c2 = st.columns(2)
        r2_c1, r2_c2 = st.columns(2)

    with r1_c1:
        k_val = st.number_input(
            "Dĺžka kľúča (k)",
            min_value=4,
            max_value=32,
            value=8,
            help="Počet bitov tajného kľúča x, ktorý sa pokúšame zistiť.",
        )
    with r2_c1:
        n_val = st.number_input(
            "Počet vzoriek (n)",
            min_value=5,
            max_value=100,
            value=16,
            help="Počet stĺpcov v matici G (počet dostupných zašumených rovníc).",
        )
    with r1_c2:
        eta_val = st.slider(
            "Chybovosť (η)",
            0.0,
            0.49,
            0.125,
            step=0.005,
            help="Pravdepodobnosť, že konkrétny bit šumu e bude 1 (nastane chyba).",
        )
    with r2_c2:
        seed_val = st.number_input(
            "Seed pre náhodnosť",
            min_value=1,
            max_value=999,
            value=42,
            help="Semienko pre generátor náhodných čísel na reprodukovateľnosť výsledkov.",
        )

    secret_x, matrix_G, noise_e, noisy_z, clean_z = generate_lpn_instance(
        k_val, n_val, eta_val, seed=seed_val
    )

    observed_eta = float(np.mean(noise_e))
    error_count = int(np.sum(noise_e))

    with right_col:
        with st.container(border=True):
            st.metric(
                label="Nameraný šum (e)",
                value=f"{error_count} z {n_val} chýb",
                delta=f"podiel {observed_eta * 100:.1f} % (cieľ {eta_val * 100:.1f} %)",
                delta_color="normal",
                help="Skutočný počet a podiel chybových bitov (eᵢ = 1) v aktuálne vygenerovanej inštancii.",
            )

            st.metric(
                label="Rozmer matice G",
                value=f"{k_val} × {n_val}",
                delta=f"pomer rovníc {n_val / k_val:.2f}× k",
                delta_color="off",
                help="Matica G má k riadkov (dĺžka kľúča) a n stĺpcov (počet vzoriek).",
            )

            detail_box = (
                st.popover("Teória LPN rovnice", use_container_width=True)
                if hasattr(st, "popover")
                else st.expander("Teória LPN rovnice", expanded=False)
            )

            with detail_box:
                st.markdown(
                    rf"""
                    **Anatómia rovnice $z = xG \oplus e \pmod 2$**

                    1. **Tajný kľúč $x \in \mathbb{{F}}_2^{{{k_val}}}$:**
                       Náhodný binárny vektor dĺžky $k = {k_val}$.

                    2. **Generujúca matica $G \in \mathbb{{F}}_2^{{{k_val} \times {n_val}}}$:**
                       Každý z $n = {n_val}$ stĺpcov $g_i$ predstavuje jednu verejnú rovnicu.

                    3. **Bernoulliho šum $e \in \mathbb{{F}}_2^{{{n_val}}}$:**
                       Každý bit $e_i = 1$ nastane nezávisle s pravdepodobnosťou $\eta = {eta_val:.3f}$ a prevráti výsledok.
                    """
                )

    st.divider()
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric(
            "Tajný kľúč x",
            format_array(secret_x),
            f"{k_val} bitov",
            help="Tajný vektor x dĺžky k, ktorý je v reálnom scenári neznámy.",
        )
    with m_col2:
        st.metric(
            "Čistý súčin xG",
            format_array(clean_z),
            f"{n_val} bitov bez šumu",
            help="Výsledok skalárneho súčinu kľúča x s maticou G bez pridaného šumu.",
        )
    with m_col3:
        st.metric(
            "Šum e (podiel 1)",
            f"{observed_eta:.3f}",
            f"{error_count} chýb z {n_val}",
            help="Skutočne nameraný podiel chybových bitov 1 vo vygenerovanom vektore e.",
        )
    with m_col4:
        st.metric(
            "Pozorované z",
            format_array(noisy_z),
            "z = (xG ⊕ e) mod 2",
            help="Výsledný vektor pozorovaní z = xG + e, ktorý získava útočník.",
        )

    with st.expander(
        "Teória a použité vzorce (kliknite pre zobrazenie)",
        expanded=False,
    ):
        st.markdown(
            r"""
        1. **Definícia LPN problému nad $\mathbb{F}_2$:**
           Pre tajný vektor $x \in \mathbb{F}_2^k$, náhodnú maticu $G \in \mathbb{F}_2^{k \times n}$ a vektor šumu $e \in \mathbb{F}_2^n$ (kde $\Pr[e_i = 1] = \eta$) dostáva útočník dvojicu $(G, z)$:
           $$z = xG \oplus e \pmod 2$$

        2. **Jedna LPN vzorka ($i$-ty stĺpec matice $G$):**
           $$z_i = \langle x, g_i \rangle \oplus e_i \pmod 2 = \left(\bigoplus_{j=1}^{k} x_j \cdot G_{j, i}\right) \oplus e_i$$

        3. **Význam šumu $\eta$:**
           - Pri $\eta = 0$ ide o bezšumovú sústavu riešiteľnú Gaussovou elimináciou v polynomiálnom čase.
           - Pri $0 < \eta < 0{,}5$ sa chyby pri sčítavaní rovníc šíria a riešenie je pre bežnú lineárnu algebru nestabilné.
        """
        )

    st.divider()
    st.subheader("1. Vizualizácia matice G a šumu e")

    selected_col = st.slider(
        "Vyberte stĺpec / vzorku na zvýraznenie (index i):",
        0,
        n_val - 1,
        0,
        help="Posuvník na výber konkrétneho stĺpca z matice G pre zobrazenie detailného výpočtu a jeho zvýraznenie vo vizualizáciách.",
    )

    text_matrix = matrix_G.astype(str) if n_val <= 30 and k_val <= 16 else None

    fig_g = px.imshow(
        matrix_G,
        text_auto=True if text_matrix is not None else False,
        color_continuous_scale=[[0, "#ffffff"], [1, "#1f77b4"]],
        labels=dict(x="Stĺpec / Vzorka (i)", y="Riadok / Bit kľúča (k)"),
        aspect="auto",
    )
    fig_g.add_shape(
        type="rect",
        x0=selected_col - 0.5,
        x1=selected_col + 0.5,
        y0=-0.5,
        y1=k_val - 0.5,
        line=dict(color="#ff7f0e", width=3),
    )
    fig_g.update_layout(
        coloraxis_showscale=False,
        height=300,
        margin=dict(l=20, r=20, t=15, b=20),
    )

    bar_colors = ["#1f77b4" for _ in noise_e]
    bar_colors[selected_col] = "#ff7f0e"

    fig_e = go.Figure()
    fig_e.add_trace(
        go.Bar(
            x=list(range(n_val)),
            y=noise_e,
            marker_color=bar_colors,
            name="Šum eᵢ",
        )
    )
    fig_e.add_vrect(
        x0=selected_col - 0.5,
        x1=selected_col + 0.5,
        fillcolor="#ff7f0e",
        opacity=0.18,
        line_width=2,
        line_color="#ff7f0e",
    )
    fig_e.update_layout(
        xaxis_title="Index vzorky (i)",
        yaxis_title="Chyba (0 = NIE, 1 = ÁNO)",
        height=300,
        yaxis=dict(tickvals=[0, 1]),
        margin=dict(l=20, r=20, t=15, b=20),
    )

    tab1, tab2, tab3 = st.tabs(
        ["Vedľa seba", "Matica G", "Rozloženie šumu"]
    )

    with tab1:
        col_fig1, col_fig2 = st.columns(2)
        with col_fig1:
            st.markdown(
                f"##### Matica $G$ ($k \\times n$) — vzorka {selected_col}",
                help="Modrá = 1, Biela = 0. Oranžový rám vyznačuje aktuálne vybranú vzorku z posuvníka.",
            )
            st.plotly_chart(fig_g, use_container_width=True, key="fig_g_tab1")
        with col_fig2:
            st.markdown(
                f"##### Rozloženie šumu $e$ — vzorka {selected_col}",
                help="Modrá = chyba eᵢ = 1, prázdne miesto = bez chyby eᵢ = 0. Oranžová = vybraná vzorka z posuvníka.",
            )
            st.plotly_chart(fig_e, use_container_width=True, key="fig_e_tab1")

    with tab2:
        st.markdown("##### Detailná štruktúra generujúcej matice $G$")
        st.plotly_chart(fig_g, use_container_width=True, key="fig_g_tab2")

    with tab3:
        st.markdown("##### Detailné rozloženie chýb vo vektore $e$")
        st.plotly_chart(fig_e, use_container_width=True, key="fig_e_tab3")

    col_names = [
        f"({c})" if c == selected_col else f"g_{c}" for c in range(n_val)
    ]
    df_G = pd.DataFrame(
        matrix_G,
        index=[f"x_{r}" for r in range(k_val)],
        columns=col_names,
    )

    target_col_name = f"({selected_col})"

    def highlight_selected_column(s):
        if s.name == target_col_name:
            return ["background-color: #1f77b4; color: white; font-weight: bold"] * len(s)
        return [""] * len(s)

    styled_df = df_G.style.apply(highlight_selected_column, axis=0)

    with st.expander(
        f"Tabuľka celej matice G ({k_val} × {n_val}) s vyznačením vzorky ({selected_col})",
        expanded=True,
    ):
        st.caption(
            f"Vybraný stĺpec vzorky {selected_col} je zvýraznený modrou farbou a v hlavičke označený ako **({selected_col})**."
        )
        st.dataframe(styled_df, use_container_width=True)

    st.divider()
    st.subheader(f"2. Detail vybranej vzorky #{selected_col}")

    g_i = matrix_G[:, selected_col]
    dot_prod = int((secret_x @ g_i) % 2)
    e_i = int(noise_e[selected_col])
    z_i = int(noisy_z[selected_col])

    c_smp1, c_smp2, c_smp3, c_smp4 = st.columns(4)
    with c_smp1:
        st.info(f"**Zobrazená: vzorka #{selected_col}**")
    with c_smp2:
        st.metric(
            "Skalárny súčin ⟨x, gᵢ⟩",
            f"{dot_prod}",
            "výsledok mod 2",
            help="Čistý súčin tajného kľúča x a vybraného stĺpca gᵢ pred pridaním šumu.",
        )
    with c_smp3:
        st.metric(
            "Chybový bit (eᵢ)",
            f"{e_i}",
            "1 = chyba | 0 = bez chyby",
            help="Hodnota Bernoulliho šumu eᵢ pre túto konkrétnu vzorku.",
        )
    with c_smp4:
        st.metric(
            "Výsledný bit (zᵢ)",
            f"{z_i}",
            f"{dot_prod} ⊕ {e_i} mod 2",
            help="Pozorovaný výstupný bit zᵢ = (⟨x, gᵢ⟩ ⊕ eᵢ) mod 2.",
        )

    vec_c1, vec_c2 = st.columns(2)
    with vec_c1:
        st.code(f"x = {format_array(secret_x)}")
        st.caption("Tajný kľúč x")
    with vec_c2:
        st.code(f"g_{selected_col} = {format_array(g_i)}")
        st.caption(f"{selected_col}. stĺpec matice G")

    products = [f"({x_b}·{g_b})" for x_b, g_b in zip(secret_x, g_i)]
    calc_steps_str = " ⊕ ".join(products)
    eval_steps_str = " ⊕ ".join([str(x_b * g_b) for x_b, g_b in zip(secret_x, g_i)])

    status_e = (
        "pôvodný bit sa PREVRÁTIL (nastala chyba)"
        if e_i == 1
        else "pôvodný bit zostal NEZMENENÝ (bez chyby)"
    )

    st.info(
        f"#### Kompletný príklad výpočtu pre vzorku $i = {selected_col}$:\n\n"
        f"**1. Krok: Výpočet čistého skalárneho súčinu $\\langle x, g_{{{selected_col}}} \\rangle$**\n"
        f"$$\\langle x, g_{{{selected_col}}} \\rangle = {calc_steps_str}$$\n"
        f"$$\\langle x, g_{{{selected_col}}} \\rangle = {eval_steps_str} = {dot_prod} \\pmod 2$$\n\n"
        f"**2. Krok: Pripočítanie šumu $e_{{{selected_col}}}$ mod 2**\n"
        f"$$z_{{{selected_col}}} = (x \\cdot g_{{{selected_col}}}) \\oplus e_{{{selected_col}}} = {dot_prod} \\oplus {e_i} = \\mathbf{{{z_i}}}$$\n\n"
        f"*Výsledok:* Šum pre túto vzorku je $e_{{{selected_col}}} = {e_i}$, takže {status_e}."
    )


if __name__ == "__main__":
    render()