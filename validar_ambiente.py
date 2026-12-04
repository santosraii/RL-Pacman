"""Executa o verificador oficial do Gymnasium no ambiente Pac-Man."""

from gymnasium.utils.env_checker import check_env

from pacman_env import PacmanEnv


if __name__ == "__main__":
    ambiente = PacmanEnv()
    check_env(ambiente)
    ambiente.close()
    print("Ambiente validado pelo Gymnasium.")