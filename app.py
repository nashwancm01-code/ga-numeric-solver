import math
import random
import streamlit as st
import matplotlib.pyplot as plt

# KONFIGURASI HALAMAN & STYLING MINIMALIS
st.set_page_config(
    page_title="Genetic Algorithm Optimizer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .header-box {
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
        }
        .header-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.2rem;
        }
        .header-sub {
            font-size: 0.95rem;
            color: #475569;
        }
        .kpi-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.2rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 0.25rem;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0f172a;
            font-family: monospace;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #0f766e;
            margin-top: 0.2rem;
        }
        .trace-box {
            background-color: #f8fafc;
            border-left: 3px solid #0f766e;
            padding: 0.85rem 1rem;
            border-radius: 0 8px 8px 0;
            font-family: monospace;
            font-size: 0.86rem;
            line-height: 1.6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# FUNGSI INTI GENETIC ALGORITHM (PURE PYTHON - FROM SCRATCH)

def objective_function(x, y):
    """Fungsi objektif dari soal: f(x, y) = (x + 2y - 7)^2 + (2x + y - 5)^2"""
    return (x + 2.0 * y - 7.0) ** 2 + (2.0 * x + y - 5.0) ** 2


def fitness_function(f_val):
    """Mengubah masalah minimasi f(x,y) -> 0 menjadi maksimasi Fitness -> 1."""
    return 1.0 / (1.0 + f_val)


def binary_to_decimal(bits):
    """Konversi manual list bit [0, 1, ...] ke bilangan bulat desimal."""
    decimal = 0
    for bit in bits:
        decimal = decimal * 2 + bit
    return decimal


def decode_chromosome(chrom, bits_per_var, x_min, x_max):
    """Memecah kromosom biner menjadi nilai riil (x, y) sesuai rentang pencarian."""
    x_bits = chrom[:bits_per_var]
    y_bits = chrom[bits_per_var:]

    max_int = (2 ** bits_per_var) - 1
    x_val = x_min + (binary_to_decimal(x_bits) / max_int) * (x_max - x_min)
    y_val = x_min + (binary_to_decimal(y_bits) / max_int) * (x_max - x_min)
    return x_val, y_val


def init_population(pop_size, chrom_len):
    """Inisialisasi populasi awal berupa kumpulan kromosom biner acak."""
    population = []
    for _ in range(pop_size):
        chrom = [random.randint(0, 1) for _ in range(chrom_len)]
        population.append(chrom)
    return population


def evaluate_population(population, bits_per_var, x_min, x_max):
    """Menghitung dekode (x, y), nilai objektif f(x, y), dan fitness tiap individu."""
    evaluated = []
    for chrom in population:
        x, y = decode_chromosome(chrom, bits_per_var, x_min, x_max)
        f_val = objective_function(x, y)
        fit = fitness_function(f_val)
        evaluated.append({
            "chrom": chrom,
            "x": x,
            "y": y,
            "f_val": f_val,
            "fitness": fit,
        })
    return evaluated


def roulette_wheel_selection(evaluated):
    """Seleksi induk proporsional terhadap nilai fitness (Roulette-Wheel)."""
    total_fitness = sum(ind["fitness"] for ind in evaluated)
    if total_fitness == 0:
        return random.choice(evaluated)["chrom"][:]

    pick = random.uniform(0.0, total_fitness)
    cumulative = 0.0
    for ind in evaluated:
        cumulative += ind["fitness"]
        if cumulative >= pick:
            return ind["chrom"][:]
    return evaluated[-1]["chrom"][:]


def tournament_selection(evaluated, k=3):
    """Seleksi induk dengan mengadu k individu acak dan mengambil fitness tertinggi."""
    k = min(k, len(evaluated))
    candidates = random.sample(evaluated, k)
    best = max(candidates, key=lambda ind: ind["fitness"])
    return best["chrom"][:]


def crossover(p1, p2, pc, method="One-Point"):
    """Menghasilkan 2 anak dari 2 induk berdasarkan probabilitas crossover (pc)."""
    length = len(p1)
    if random.random() > pc or length < 2:
        return p1[:], p2[:], None

    if method == "One-Point":
        point = random.randint(1, length - 1)
        c1 = p1[:point] + p2[point:]
        c2 = p2[:point] + p1[point:]
        return c1, c2, f"Titik potong: {point}"

    elif method == "Two-Point":
        pt1 = random.randint(1, length - 2)
        pt2 = random.randint(pt1 + 1, length - 1)
        c1 = p1[:pt1] + p2[pt1:pt2] + p1[pt2:]
        c2 = p2[:pt1] + p1[pt1:pt2] + p2[pt2:]
        return c1, c2, f"Titik potong: {pt1} & {pt2}"

    else:  # Uniform Crossover
        c1, c2 = [], []
        for i in range(length):
            if random.random() < 0.5:
                c1.append(p1[i])
                c2.append(p2[i])
            else:
                c1.append(p2[i])
                c2.append(p1[i])
        return c1, c2, "Masker acak (probabilitas 0.5 per bit)"


def mutate(chrom, pm):
    """Bit-flip mutation: membalik bit (0 <-> 1) dengan peluang pm per bit."""
    mutated = chrom[:]
    flipped_indices = []
    for i in range(len(mutated)):
        if random.random() < pm:
            mutated[i] = 1 - mutated[i]
            flipped_indices.append(i)
    return mutated, flipped_indices


def run_genetic_algorithm(
    pop_size,
    bits_per_var,
    x_min,
    x_max,
    max_gen,
    pc,
    pm,
    elitism_count,
    selection_method,
    crossover_method,
    error_threshold,
    stagnation_limit,
    seed=None,
):
    """Loop utama Genetic Algorithm sesuai alur materi."""
    if seed is not None:
        random.seed(seed)

    chrom_len = bits_per_var * 2
    population = init_population(pop_size, chrom_len)

    history = []
    snapshots = {}
    best_ever_f = float("inf")
    stagnation_counter = 0
    stop_reason = f"Mencapai batas maksimum generasi ({max_gen})"

    for gen in range(1, max_gen + 1):
        evaluated = evaluate_population(population, bits_per_var, x_min, x_max)
        # Urutkan populasi dari fitness terbesar ke terkecil
        evaluated.sort(key=lambda ind: ind["fitness"], reverse=True)

        best_ind = evaluated[0]
        avg_fitness = sum(ind["fitness"] for ind in evaluated) / pop_size
        avg_f = sum(ind["f_val"] for ind in evaluated) / pop_size

        history.append({
            "gen": gen,
            "best_x": best_ind["x"],
            "best_y": best_ind["y"],
            "best_f": best_ind["f_val"],
            "best_fitness": best_ind["fitness"],
            "avg_fitness": avg_fitness,
            "avg_f": avg_f,
        })

        # Cek kriteria berhenti: 1) Threshold error tercapai
        if best_ind["f_val"] <= error_threshold:
            snapshots[gen] = {"evaluated": evaluated, "sample_op": None}
            stop_reason = f"Threshold error tercapai (f(x, y) <= {error_threshold:.1e}) pada generasi ke-{gen}"
            break

        # Cek kriteria berhenti: 2) Stagnasi (tidak ada perbaikan)
        if best_ind["f_val"] < best_ever_f - 1e-12:
            best_ever_f = best_ind["f_val"]
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        if stagnation_counter >= stagnation_limit:
            snapshots[gen] = {"evaluated": evaluated, "sample_op": None}
            stop_reason = f"Konvergen/stagnan selama {stagnation_limit} generasi berturut-turut (generasi ke-{gen})"
            break

        # Proses reproduksi untuk generasi berikutnya (Elitism + Offspring)
        next_population = []
        for i in range(elitism_count):
            next_population.append(evaluated[i]["chrom"][:])

        sample_op = None
        while len(next_population) < pop_size:
            if selection_method == "Roulette-Wheel":
                p1 = roulette_wheel_selection(evaluated)
                p2 = roulette_wheel_selection(evaluated)
            else:
                p1 = tournament_selection(evaluated, k=3)
                p2 = tournament_selection(evaluated, k=3)

            c1_raw, c2_raw, cross_info = crossover(p1, p2, pc, crossover_method)
            c1_mut, flip1 = mutate(c1_raw, pm)
            c2_mut, flip2 = mutate(c2_raw, pm)

            # Simpan 1 contoh operasi genetika untuk tab inspeksi
            if sample_op is None:
                sample_op = {
                    "p1": p1,
                    "p2": p2,
                    "c1_raw": c1_raw,
                    "c1_mut": c1_mut,
                    "cross_info": cross_info,
                    "flipped": flip1,
                }

            next_population.append(c1_mut)
            if len(next_population) < pop_size:
                next_population.append(c2_mut)

        snapshots[gen] = {"evaluated": evaluated, "sample_op": sample_op}
        population = next_population

    return history, snapshots, stop_reason


def bits_to_str(bits, split_at):
    """Format list bit menjadi string biner dengan pemisah antara x dan y."""
    s = "".join(str(b) for b in bits)
    return f"{s[:split_at]} | {s[split_at:]}"


def build_csv(history):
    """Membuat string CSV secara manual tanpa library pandas."""
    lines = ["Generasi,Best_X,Best_Y,Objektif_f(x_y),Best_Fitness,Avg_Fitness"]
    for row in history:
        lines.append(
            f"{row['gen']},{row['best_x']:.6f},{row['best_y']:.6f},"
            f"{row['best_f']:.8e},{row['best_fitness']:.6f},{row['avg_fitness']:.6f}"
        )
    return "\n".join(lines)


# ANTARMUKA PENGGUNA (UI/UX STREAMLIT)
st.markdown(
    """
    <div class="header-box">
        <div class="header-title">Genetic Algorithm Optimizer</div>
        <div class="header-sub">
            Optimasi numerik from-scratch untuk persamaan
            <code>(x + 2y - 7)² + (2x + y - 5)² = 0</code> menggunakan representasi kromosom biner.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Panel konfigurasi di bagian atas (berbeda dari layout sidebar standar)
with st.expander("Konfigurasi Parameter Genetic Algorithm", expanded=True):
    col_a, col_b, col_c, col_d = st.columns(4)

    with col_a:
        pop_size = st.slider("Ukuran Populasi (N)", min_value=10, max_value=150, value=40, step=5)
        bits_per_var = st.slider("Resolusi Bit per Variabel", min_value=8, max_value=24, value=16, step=2)

    with col_b:
        x_min = st.number_input("Batas Bawah (x, y)", value=-10.0, step=1.0)
        x_max = st.number_input("Batas Atas (x, y)", value=10.0, step=1.0)

    with col_c:
        selection_method = st.selectbox("Metode Seleksi", ["Roulette-Wheel", "Tournament (k=3)"])
        crossover_method = st.selectbox("Operator Crossover", ["One-Point", "Two-Point", "Uniform"])

    with col_d:
        pc = st.slider("Probabilitas Crossover (pc)", min_value=0.1, max_value=1.0, value=0.80, step=0.05)
        default_pm = round(1.0 / (bits_per_var * 2), 4)
        pm = st.slider(
            f"Probabilitas Mutasi (pm) | 1/L = {default_pm}",
            min_value=0.001,
            max_value=0.200,
            value=default_pm,
            step=0.001,
            format="%.4f",
        )

    col_e, col_f, col_g, col_h = st.columns(4)
    with col_e:
        max_gen = st.number_input("Maksimum Generasi", min_value=10, max_value=1000, value=150, step=10)
    with col_f:
        elitism_count = st.slider("Jumlah Elitism", min_value=0, max_value=10, value=2, step=1)
    with col_g:
        error_threshold = st.select_slider(
            "Threshold Error f(x, y)",
            options=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
            value=1e-4,
            format_func=lambda v: f"{v:.0e}",
        )
    with col_h:
        stagnation_limit = st.number_input("Batas Stagnasi (Generasi)", min_value=10, max_value=200, value=40, step=5)

    btn_col1, btn_col2 = st.columns([1, 4])
    with btn_col1:
        run_clicked = st.button("Jalankan Optimasi", type="primary", use_container_width=True)
    with btn_col2:
        use_seed = st.checkbox("Gunakan Random Seed tetap (42) agar hasil bisa direplikasi", value=False)

if x_min >= x_max:
    st.error("Batas bawah harus lebih kecil daripada batas atas.")
    st.stop()

# Jalankan GA saat tombol ditekan atau saat aplikasi baru pertama dibuka
if run_clicked or "ga_result" not in st.session_state:
    seed_val = 42 if use_seed else None
    hist, snaps, reason = run_genetic_algorithm(
        pop_size=pop_size,
        bits_per_var=bits_per_var,
        x_min=x_min,
        x_max=x_max,
        max_gen=int(max_gen),
        pc=pc,
        pm=pm,
        elitism_count=elitism_count,
        selection_method=selection_method,
        crossover_method=crossover_method,
        error_threshold=error_threshold,
        stagnation_limit=int(stagnation_limit),
        seed=seed_val,
    )
    st.session_state["ga_result"] = {
        "history": hist,
        "snapshots": snaps,
        "stop_reason": reason,
        "params": {
            "bits_per_var": bits_per_var,
            "x_min": x_min,
            "x_max": x_max,
            "pop_size": pop_size,
        },
    }

res = st.session_state["ga_result"]
history = res["history"]
snapshots = res["snapshots"]
stop_reason = res["stop_reason"]
p_saved = res["params"]
final = history[-1]

# RINGKASAN HASIL UTAMA (KPI CARDS)
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Nilai Optimal x</div>
            <div class="kpi-value">{final['best_x']:.5f}</div>
            <div class="kpi-note">Target analitik: 1.00000</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Nilai Optimal y</div>
            <div class="kpi-value">{final['best_y']:.5f}</div>
            <div class="kpi-note">Target analitik: 3.00000</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Nilai Objektif f(x, y)</div>
            <div class="kpi-value">{final['best_f']:.3e}</div>
            <div class="kpi-note">Fitness: {final['best_fitness']:.6f}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Total Generasi</div>
            <div class="kpi-value">{final['gen']}</div>
            <div class="kpi-note">Panjang kromosom: {p_saved['bits_per_var'] * 2} bit</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.caption(f"Status berhenti: {stop_reason}")
st.write("")

# NAVIGASI TAB UTAMA
tab_viz, tab_inspect, tab_history, tab_docs = st.tabs([
    "Visualisasi & Konvergensi",
    "Inspeksi Generasi",
    "Riwayat Evolusi",
    "Dokumentasi & Rumus",
])

# --- TAB 1: VISUALISASI ---
with tab_viz:
    v1, v2 = st.columns(2)

    with v1:
        st.subheader("Kurva Konvergensi")
        gens = [h["gen"] for h in history]
        best_fs = [max(h["best_f"], 1e-12) for h in history]
        avg_fs = [max(h["avg_f"], 1e-12) for h in history]

        fig1, ax1 = plt.subplots(figsize=(6.2, 4.2))
        ax1.plot(gens, best_fs, color="#0f766e", linewidth=2.2, label="Best f(x, y)")
        ax1.plot(gens, avg_fs, color="#94a3b8", linewidth=1.3, linestyle="--", label="Rata-rata Populasi")
        ax1.set_yscale("log")
        ax1.set_xlabel("Generasi")
        ax1.set_ylabel("Nilai Objektif f(x, y) [Skala Log]")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(frameon=False)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with v2:
        st.subheader("Peta Kontur & Sebaran Populasi Akhir")
        # Membuat grid kontur 2D secara manual tanpa numpy
        grid_n = 45
        step = (p_saved["x_max"] - p_saved["x_min"]) / (grid_n - 1)
        axis_vals = [p_saved["x_min"] + i * step for i in range(grid_n)]
        Z = [[math.log10(objective_function(xv, yv) + 1.0) for xv in axis_vals] for yv in axis_vals]

        last_pop = snapshots[final["gen"]]["evaluated"]
        pop_x = [ind["x"] for ind in last_pop]
        pop_y = [ind["y"] for ind in last_pop]

        fig2, ax2 = plt.subplots(figsize=(6.2, 4.2))
        contour = ax2.contourf(axis_vals, axis_vals, Z, levels=20, cmap="YlGnBu_r", alpha=0.8)
        ax2.scatter(pop_x, pop_y, color="#0f172a", s=22, alpha=0.7, label="Individu Akhir")
        ax2.scatter([final["best_x"]], [final["best_y"]], color="#ef4444", s=85, marker="X", zorder=5, label="Solusi Terbaik GA")
        ax2.scatter([1.0], [3.0], facecolors="none", edgecolors="#ffffff", s=110, linewidths=1.8, zorder=6, label="Target (1, 3)")
        ax2.set_xlabel("Variabel x")
        ax2.set_ylabel("Variabel y")
        ax2.set_xlim(p_saved["x_min"], p_saved["x_max"])
        ax2.set_ylim(p_saved["x_min"], p_saved["x_max"])
        ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.85)
        fig2.colorbar(contour, ax=ax2, label="log10(f(x, y) + 1)")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

# --- TAB 2: INSPEKSI GENERASI ---
with tab_inspect:
    max_avail_gen = final["gen"]
    selected_gen = st.slider(
        "Pilih Generasi untuk Diinspeksi",
        min_value=1,
        max_value=max_avail_gen,
        value=1,
    )

    snap = snapshots[selected_gen]
    eval_list = snap["evaluated"]
    total_fit = sum(ind["fitness"] for ind in eval_list)

    st.subheader(f"Populasi & Probabilitas Seleksi (Generasi ke-{selected_gen})")
    table_rows = []
    for idx, ind in enumerate(eval_list[:15], start=1):
        prob_pct = (ind["fitness"] / total_fit * 100.0) if total_fit > 0 else 0.0
        table_rows.append({
            "Peringkat": idx,
            "Kromosom (x | y)": bits_to_str(ind["chrom"], p_saved["bits_per_var"]),
            "x": round(ind["x"], 5),
            "y": round(ind["y"], 5),
            "f(x, y)": f"{ind['f_val']:.4e}",
            "Fitness": round(ind["fitness"], 6),
            "Porsi Roulette (%)": round(prob_pct, 2),
        })
    st.dataframe(table_rows, use_container_width=True, hide_index=True)
    if len(eval_list) > 15:
        st.caption(f"Menampilkan 15 individu terbaik dari total {len(eval_list)} individu.")

    st.subheader("Jejak Operasi Genetika (Sampel 1 Pasangan Induk)")
    op = snap["sample_op"]
    if op is None:
        st.info("Generasi ini merupakan generasi terakhir (kriteria berhenti terpenuhi), sehingga tidak ada proses reproduksi lanjutan.")
    else:
        b = p_saved["bits_per_var"]
        cross_desc = op["cross_info"] if op["cross_info"] else "Tidak terjadi crossover (anak menyalin induk)"
        mut_desc = f"Bit terbalik di indeks {op['flipped']}" if op["flipped"] else "Tidak ada bit yang bermutasi"
        st.markdown(
            f"""
            <div class="trace-box">
                <strong>Parent 1       :</strong> {bits_to_str(op['p1'], b)}<br>
                <strong>Parent 2       :</strong> {bits_to_str(op['p2'], b)}<br>
                <strong>Crossover      :</strong> {cross_desc}<br>
                <strong>Anak (Pra-Mut) :</strong> {bits_to_str(op['c1_raw'], b)}<br>
                <strong>Mutasi         :</strong> {mut_desc}<br>
                <strong>Anak (Final)   :</strong> {bits_to_str(op['c1_mut'], b)}
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- TAB 3: RIWAYAT EVOLUSI ---
with tab_history:
    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.subheader("Log Perkembangan Tiap Generasi")
    with h_col2:
        st.download_button(
            label="Unduh Riwayat (CSV)",
            data=build_csv(history),
            file_name="riwayat_ga_optimasi.csv",
            mime="text/csv",
            use_container_width=True,
        )

    history_table = [
        {
            "Generasi": row["gen"],
            "Best x": round(row["best_x"], 6),
            "Best y": round(row["best_y"], 6),
            "Best f(x, y)": f"{row['best_f']:.5e}",
            "Best Fitness": round(row["best_fitness"], 6),
            "Rata-rata Fitness": round(row["avg_fitness"], 6),
        }
        for row in history
    ]
    st.dataframe(history_table, use_container_width=True, hide_index=True)

# --- TAB 4: DOKUMENTASI & RUMUS ---
with tab_docs:
    st.subheader("Formulasi Matematis & Alur Algoritma")
    st.markdown("Program ini mengimplementasikan tahapan Genetic Algorithm secara manual:")

    st.markdown("**1. Representasi & Dekode Kromosom Biner**")
    st.latex(r"x = x_{\min} + \frac{\text{decimal}(\text{bit}_x)}{2^B - 1} \cdot (x_{\max} - x_{\min})")
    st.markdown("Setiap kromosom terdiri dari $2B$ bit ($B$ bit pertama untuk variabel $x$ dan $B$ bit berikutnya untuk variabel $y$).")

    st.markdown("**2. Fungsi Objektif & Fungsi Fitness**")
    st.latex(r"f(x, y) = (x + 2y - 7)^2 + (2x + y - 5)^2")
    st.latex(r"\text{Fitness}(x, y) = \frac{1}{1 + f(x, y)}")
    st.markdown("Semakin kecil nilai $f(x, y)$ (mendekati $0$), semakin besar nilai fitness-nya (mendekati $1$).")

    st.markdown("**3. Operator Genetika & Kriteria Berhenti**")
    st.markdown(
        """
        * **Seleksi Induk:** Menggunakan *Roulette-Wheel* (probabilitas terpilih proporsional terhadap fitness: $P_i = \\frac{\\text{Fitness}_i}{\\sum \\text{Fitness}}$) atau *Tournament Selection*.
        * **Crossover:** Mendukung *One-Point*, *Two-Point*, dan *Uniform Crossover* dengan peluang $p_c$ (umumnya $0.6 - 0.9$).
        * **Mutasi:** Menggunakan *Bit-Flip Mutation* dengan laju mutasi default $p_m = 1/L$ di mana $L$ adalah panjang total kromosom.
        * **Replacement & Elitism:** Generasi baru menggantikan populasi lama (*generational replacement*), sambil menyalin individu terbaik secara utuh (*elitism*) agar solusi terbaik tidak hilang.
        * **Kriteria Berhenti:** Iterasi berhenti jika mencapai generasi maksimum, error $f(x,y)$ memenuhi threshold, atau tidak terjadi perbaikan selama beberapa generasi berturut-turut.
        """
    )
