from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


J = 1.0
KB = 1.0
TC_ONSAGER = 2.0 / math.log(1.0 + math.sqrt(2.0))


@dataclass(frozen=True)
class SimulationConfig:
    equil_sweeps: int
    sample_sweeps: int
    sample_every: int
    seed: int


def checkerboard_masks(L: int) -> tuple[np.ndarray, np.ndarray]:
    parity = (np.indices((L, L)).sum(axis=0) & 1).astype(bool)
    return ~parity, parity


def metropolis_sweep(
    spins: np.ndarray,
    beta: float,
    field: float,
    masks: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> None:
    for mask in masks:
        nn_sum = (
            np.roll(spins, 1, axis=0)
            + np.roll(spins, -1, axis=0)
            + np.roll(spins, 1, axis=1)
            + np.roll(spins, -1, axis=1)
        )
        delta_e = 2.0 * spins * (J * nn_sum + field)
        accept = mask & (
            (delta_e <= 0.0)
            | (rng.random(spins.shape) < np.exp(-beta * delta_e))
        )
        spins[accept] *= -1


def energy_per_spin(spins: np.ndarray, field: float) -> float:
    right = np.roll(spins, -1, axis=1)
    down = np.roll(spins, -1, axis=0)
    exchange = -J * np.sum(spins * (right + down))
    zeeman = -field * np.sum(spins)
    return float((exchange + zeeman) / spins.size)


def run_temperature_series(
    L: int,
    field: float,
    temperatures: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    spins = np.ones((L, L), dtype=np.int8)
    masks = checkerboard_masks(L)
    rows: list[dict[str, float]] = []

    for T in temperatures:
        beta = 1.0 / (KB * T)
        for _ in range(config.equil_sweeps):
            metropolis_sweep(spins, beta, field, masks, rng)

        m_abs_samples: list[float] = []
        m_signed_samples: list[float] = []
        e_samples: list[float] = []
        for sweep in range(config.sample_sweeps):
            metropolis_sweep(spins, beta, field, masks, rng)
            if sweep % config.sample_every == 0:
                m = float(np.mean(spins))
                m_abs_samples.append(abs(m))
                m_signed_samples.append(m)
                e_samples.append(energy_per_spin(spins, field))

        m_abs_array = np.array(m_abs_samples)
        m_signed_array = np.array(m_signed_samples)
        e_array = np.array(e_samples)
        rows.append(
            {
                "L": L,
                "N": L * L,
                "H_over_J": field,
                "kBT_over_J": float(T),
                "m_abs": float(m_abs_array.mean()),
                "m_abs_std": float(m_abs_array.std(ddof=1)),
                "m_abs_stderr": float(m_abs_array.std(ddof=1) / math.sqrt(len(m_abs_array))),
                "m_signed": float(m_signed_array.mean()),
                "energy_per_spin": float(e_array.mean()),
                "samples": len(m_abs_array),
            }
        )

    return rows


def run_job(job: tuple[int, int, float, np.ndarray, SimulationConfig]) -> tuple[int, float, list[dict[str, float]]]:
    job_index, L, field, temperatures, config = job
    rng = np.random.default_rng(config.seed + 7919 * job_index)
    rows = run_temperature_series(L, field, temperatures, config, rng)
    return L, field, rows


def make_temperatures(quick: bool) -> tuple[np.ndarray, np.ndarray]:
    if quick:
        return (
            np.arange(1.0, 3.0001, 0.10),
            np.concatenate([np.arange(1.0, 10.0001, 1.0), np.arange(12.0, 20.0001, 2.0)]),
        )
    return (
        np.arange(1.0, 3.0001, 0.05),
        np.concatenate([np.arange(1.0, 10.0001, 0.5), np.arange(11.0, 20.0001, 1.0)]),
    )


def make_config(args: argparse.Namespace) -> SimulationConfig:
    if args.quick:
        return SimulationConfig(
            equil_sweeps=args.equil_sweeps or 80,
            sample_sweeps=args.sample_sweeps or 120,
            sample_every=args.sample_every,
            seed=args.seed,
        )
    return SimulationConfig(
        equil_sweeps=args.equil_sweeps or 350,
        sample_sweeps=args.sample_sweeps or 550,
        sample_every=args.sample_every,
        seed=args.seed,
    )


def plot_article_style(data: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 9,
        }
    )

    def setup_axis(ax, title: str, xlim: tuple[float, float]) -> None:
        ax.set_title(title)
        ax.set_xlabel(r"Temperatura $k_B T/J$")
        ax.set_ylabel(r"Magnetizacao por sitio $|m|$")
        ax.set_ylim(-0.03, 1.04)
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.axvline(TC_ONSAGER, color="#9b1c1c", linestyle="--", linewidth=1.0)
        ax.text(
            TC_ONSAGER + 0.03,
            0.08,
            r"$T_c=2.269$",
            color="#9b1c1c",
            fontsize=8,
            rotation=90,
            va="bottom",
        )

    def plot_subset(ax, subset: pd.DataFrame) -> None:
        ax.plot(
            subset["kBT_over_J"],
            subset["m_abs"],
            color="black",
            linewidth=1.0,
            alpha=0.8,
        )
        ax.errorbar(
            subset["kBT_over_J"],
            subset["m_abs"],
            yerr=subset["m_abs_stderr"],
            fmt="+",
            color="black",
            ecolor="#555555",
            elinewidth=0.5,
            capsize=1.8,
            markersize=5,
        )

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
    for ax, L in zip(axes, [100, 120], strict=True):
        subset = data[(data["H_over_J"] == 0.0) & (data["L"] == L)].sort_values("kBT_over_J")
        plot_subset(ax, subset)
        setup_axis(ax, f"Rede {L} x {L}, H/J = 0.0", (0.95, 3.05))
    fig.suptitle("Modelo de Ising 2D sem campo externo", fontsize=12)
    for suffix in ["png", "pdf"]:
        fig.savefig(output_dir / f"figura1_H0_L100_L120.{suffix}", bbox_inches="tight")
    plt.close(fig)

    for number, fields in [(2, [0.5, 1.0]), (3, [1.5, 2.0])]:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
        for ax, field in zip(axes, fields, strict=True):
            subset = data[(data["H_over_J"] == field) & (data["L"] == 100)].sort_values("kBT_over_J")
            plot_subset(ax, subset)
            setup_axis(ax, f"Rede 100 x 100, H/J = {field:.1f}", (0.8, 20.4))
        fig.suptitle("Modelo de Ising 2D com campo magnetico externo", fontsize=12)
        for suffix in ["png", "pdf"]:
            fig.savefig(output_dir / f"figura{number}_H{fields[0]:.1f}_H{fields[1]:.1f}_L100.{suffix}", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    for field, color in zip([0.0, 0.5, 1.0, 1.5, 2.0], ["black", "#1b6ca8", "#2a9d55", "#c47f00", "#9b1c1c"], strict=True):
        subset = data[(data["L"] == 100) & (data["H_over_J"] == field)].sort_values("kBT_over_J")
        if subset.empty:
            continue
        ax.plot(subset["kBT_over_J"], subset["m_abs"], marker="o", markersize=3, linewidth=1.2, label=f"H/J={field:.1f}", color=color)
    ax.axvline(TC_ONSAGER, color="#9b1c1c", linestyle="--", linewidth=1.0, label=r"$T_c$ de Onsager")
    ax.set_xlabel(r"Temperatura $k_B T/J$")
    ax.set_ylabel(r"Magnetizacao por sitio $|m|$")
    ax.set_ylim(-0.03, 1.04)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    fig.savefig(output_dir / "figura_resumo_campos_L100.png", bbox_inches="tight")
    fig.savefig(output_dir / "figura_resumo_campos_L100.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report_notes(data: pd.DataFrame, output_dir: Path, config: SimulationConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    h0_l100 = data[(data["H_over_J"] == 0.0) & (data["L"] == 100)].sort_values("kBT_over_J")
    diffs = np.gradient(h0_l100["m_abs"].to_numpy(), h0_l100["kBT_over_J"].to_numpy())
    idx = int(np.argmin(diffs))
    tc_est = float(h0_l100.iloc[idx]["kBT_over_J"])

    text = f"""# Secao sugerida: simulacoes computacionais

Foi simulado o modelo de Ising bidimensional em uma rede quadrada L x L, com spins s_i = +/-1,
condicoes periodicas de contorno e interacao apenas entre primeiros vizinhos. A Hamiltoniana usada foi

E = -J sum_<ij> s_i s_j - H sum_i s_i,

com J = 1 e k_B = 1. A atualizacao foi feita pelo algoritmo de Metropolis. Para uma tentativa de inversao
de spin, usou-se Delta E = 2 s_i (J sum_nn s_j + H), aceitando a inversao com probabilidade
min(1, exp(-Delta E / T)).

O parametro de ordem escolhido foi a magnetizacao por sitio em modulo,

|m| = |(1/N) sum_i s_i|.

Foram descartadas {config.equil_sweeps} varreduras de equilibrio para cada temperatura e, em seguida,
foram usadas {config.sample_sweeps} varreduras de amostragem, registrando uma medida a cada
{config.sample_every} varreduras. A semente pseudoaleatoria foi {config.seed}.

Para H/J = 0, as redes 100 x 100 e 120 x 120 mostram queda abrupta da magnetizacao perto da
temperatura critica exata de Onsager, k_B T_c/J = {TC_ONSAGER:.6f}. Pela maior inclinacao numerica
da curva da rede 100 x 100, a transicao aparece em torno de k_B T/J ~= {tc_est:.2f}. A diferenca em relacao
ao valor exato e esperada em simulacoes finitas e com tempo de Monte Carlo limitado.

Para H/J = 0.5, 1.0, 1.5 e 2.0, a magnetizacao decai de forma continua e cada vez mais suave com a
temperatura. O campo externo quebra explicitamente a simetria s -> -s e elimina a singularidade de segunda
ordem observada no caso H = 0.
"""
    (output_dir / "secao_simulacoes.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulacao Monte Carlo do modelo de Ising 2D.")
    parser.add_argument("--output", default="output", help="Diretorio de saida.")
    parser.add_argument("--seed", type=int, default=20260704, help="Semente pseudoaleatoria.")
    parser.add_argument("--quick", action="store_true", help="Roda uma versao rapida para teste.")
    parser.add_argument("--equil-sweeps", type=int, default=None, help="Varreduras de equilibrio por temperatura.")
    parser.add_argument("--sample-sweeps", type=int, default=None, help="Varreduras de medida por temperatura.")
    parser.add_argument("--sample-every", type=int, default=5, help="Intervalo entre medidas.")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="Processos paralelos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_config(args)
    output_root = Path(args.output)
    data_dir = output_root / "dados"
    graph_dir = output_root / "graficos"
    notes_dir = output_root / "texto"
    data_dir.mkdir(parents=True, exist_ok=True)

    temps_h0, temps_field = make_temperatures(args.quick)
    jobs = [
        (100, 0.0, temps_h0),
        (120, 0.0, temps_h0),
        (100, 0.5, temps_field),
        (100, 1.0, temps_field),
        (100, 1.5, temps_field),
        (100, 2.0, temps_field),
    ]

    indexed_jobs = [(index, L, field, temperatures, config) for index, (L, field, temperatures) in enumerate(jobs)]
    all_rows: list[dict[str, float]] = []

    if args.workers == 1:
        for job in indexed_jobs:
            _, L, field, temperatures, _ = job
            print(f"Rodando L={L}, H/J={field:.1f}, {len(temperatures)} temperaturas...")
            _, _, rows = run_job(job)
            all_rows.extend(rows)
            pd.DataFrame(rows).to_csv(data_dir / f"ising_L{L}_H{field:.1f}.csv", index=False)
    else:
        print(f"Rodando {len(indexed_jobs)} casos em ate {args.workers} processos...")
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_job, job): job for job in indexed_jobs}
            for future in as_completed(futures):
                _, L, field, temperatures, _ = futures[future]
                _, _, rows = future.result()
                print(f"Concluido L={L}, H/J={field:.1f}, {len(temperatures)} temperaturas.")
                all_rows.extend(rows)
                pd.DataFrame(rows).to_csv(data_dir / f"ising_L{L}_H{field:.1f}.csv", index=False)

    data = pd.DataFrame(all_rows)
    data.to_csv(data_dir / "ising_todos_resultados.csv", index=False)
    plot_article_style(data, graph_dir)
    write_report_notes(data, notes_dir, config)
    print(f"Dados salvos em: {data_dir}")
    print(f"Graficos salvos em: {graph_dir}")
    print(f"Texto sugerido salvo em: {notes_dir / 'secao_simulacoes.md'}")


if __name__ == "__main__":
    main()
