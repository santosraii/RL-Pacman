"""Agente SARSA tabular para o ambiente PacmanPO."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


Observacao = Dict[str, object]


class AgenteSARSA:
    """SARSA com tabela esparsa indexada pela observacao local."""

    def __init__(
        self,
        n_acoes: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        decaimento_epsilon: float = 0.995,
        seed: int | None = None,
    ) -> None:
        self.n_acoes = n_acoes
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.decaimento_epsilon = decaimento_epsilon
        self.random = np.random.default_rng(seed)
        self.q: Dict[bytes, np.ndarray] = {}

    @staticmethod
    def codificar_estado(observacao: Observacao) -> bytes:
        visao = np.asarray(observacao["visao_local"], dtype=np.int8)
        timer = int(observacao["timer_poder"])
        return visao.tobytes() + bytes((timer,))

    def valores_acao(self, estado: bytes) -> np.ndarray:
        return self.q.setdefault(estado, np.zeros(self.n_acoes, dtype=np.float32))

    def escolher_acao(self, observacao: Observacao, explorar: bool = True) -> int:
        if explorar and self.random.random() < self.epsilon:
            return int(self.random.integers(self.n_acoes))

        valores = self.valores_acao(self.codificar_estado(observacao))
        melhores = np.flatnonzero(valores == valores.max())
        return int(self.random.choice(melhores))

    def treinar(self, ambiente, episodios: int = 1000, max_passos: int = 200, seed: int = 0) -> List[float]:
        historico: List[float] = []
        for episodio in range(episodios):
            observacao, _ = ambiente.reset(seed=seed + episodio)
            estado = self.codificar_estado(observacao)
            acao = self.escolher_acao(observacao)
            recompensa_total = 0.0

            for passo in range(max_passos):
                proxima_obs, recompensa, terminou, truncado, _ = ambiente.step(acao)
                proximo_estado = self.codificar_estado(proxima_obs)
                fim = terminou or truncado or passo == max_passos - 1
                valores = self.valores_acao(estado)

                if fim:
                    alvo = recompensa
                else:
                    proxima_acao = self.escolher_acao(proxima_obs)
                    alvo = recompensa + self.gamma * self.valores_acao(proximo_estado)[proxima_acao]

                valores[acao] += self.alpha * (alvo - valores[acao])
                recompensa_total += recompensa
                if fim:
                    break
                estado, acao = proximo_estado, proxima_acao

            historico.append(recompensa_total)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.decaimento_epsilon)

        return historico


def avaliar(ambiente, agente: AgenteSARSA, episodios: int = 100, max_passos: int = 200, seed: int = 10000):
    recompensas: List[float] = []
    vitorias = 0
    for episodio in range(episodios):
        observacao, _ = ambiente.reset(seed=seed + episodio)
        recompensa_total = 0.0
        for _ in range(max_passos):
            acao = agente.escolher_acao(observacao, explorar=False)
            observacao, recompensa, terminou, truncado, info = ambiente.step(acao)
            recompensa_total += recompensa
            if terminou or truncado:
                vitorias += info.get("motivo_termino") == "vitoria"
                break
        recompensas.append(recompensa_total)

    return {
        "recompensa_media": float(np.mean(recompensas)),
        "taxa_vitoria": vitorias / episodios,
        "recompensas": recompensas,
    }


def avaliar_aleatorio(ambiente, episodios: int = 100, max_passos: int = 200, seed: int = 10000):
    random = np.random.default_rng(seed)
    recompensas: List[float] = []
    vitorias = 0
    for episodio in range(episodios):
        observacao, _ = ambiente.reset(seed=seed + episodio)
        recompensa_total = 0.0
        for _ in range(max_passos):
            acao = int(random.integers(ambiente.action_space.n))
            observacao, recompensa, terminou, truncado, info = ambiente.step(acao)
            recompensa_total += recompensa
            if terminou or truncado:
                vitorias += info.get("motivo_termino") == "vitoria"
                break
        recompensas.append(recompensa_total)

    return {
        "recompensa_media": float(np.mean(recompensas)),
        "taxa_vitoria": vitorias / episodios,
        "recompensas": recompensas,
    }