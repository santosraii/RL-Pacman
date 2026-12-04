"""Treina e avalia SARSA no ambiente Pac-Man."""

import argparse
from statistics import mean, stdev

from agentes import AgenteSARSA, avaliar, avaliar_aleatorio
from pacman_env import PacmanEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodios", type=int, default=5000)
    parser.add_argument("--max-passos", type=int, default=50)
    parser.add_argument("--repeticoes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.episodios < 1 or args.max_passos < 1 or args.repeticoes < 1:
        parser.error("episodios, max-passos e repeticoes devem ser positivos")

    taxas_aleatorias = []
    taxas_sarsa = []
    recompensas_aleatorias = []
    recompensas_sarsa = []

    for repeticao in range(args.repeticoes):
        seed = args.seed + repeticao
        ambiente = PacmanEnv(observation_size=3, seed=seed)
        agente = AgenteSARSA(ambiente.action_space.n, seed=seed)

        print(f"Treino {repeticao + 1}/{args.repeticoes} (seed {seed})...")
        agente.treinar(
            ambiente,
            episodios=args.episodios,
            max_passos=args.max_passos,
            seed=seed,
        )
        seed_avaliacao = args.seed + 100_000 + repeticao * 1000
        referencia = avaliar_aleatorio(
            ambiente,
            episodios=100,
            max_passos=args.max_passos,
            seed=seed_avaliacao,
        )
        resultado = avaliar(
            ambiente,
            agente,
            episodios=100,
            max_passos=args.max_passos,
            seed=seed_avaliacao,
        )
        taxas_aleatorias.append(referencia["taxa_vitoria"] * 100)
        taxas_sarsa.append(resultado["taxa_vitoria"] * 100)
        recompensas_aleatorias.append(referencia["recompensa_media"])
        recompensas_sarsa.append(resultado["recompensa_media"])
        print(
            f"  Politica aleatoria: {referencia['taxa_vitoria']:.1%}; "
            f"SARSA: {resultado['taxa_vitoria']:.1%}"
        )
        ambiente.close()

    def resumo(valores):
        desvio = stdev(valores) if len(valores) > 1 else 0.0
        return f"{mean(valores):.1f} +/- {desvio:.1f}"

    print(f"\nResumo sobre {args.repeticoes} treinamentos e 100 episodios de avaliacao por treino:")
    print(f"  Vitorias aleatorias (%): {resumo(taxas_aleatorias)}")
    print(f"  Vitorias SARSA (%): {resumo(taxas_sarsa)}")
    print(f"  Recompensa aleatoria: {resumo(recompensas_aleatorias)}")
    print(f"  Recompensa SARSA: {resumo(recompensas_sarsa)}")


if __name__ == "__main__":
    main()