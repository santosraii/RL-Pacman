# RL-Pacman

Ambiente de Pac-Man com observação parcial para a disciplina de aprendizado por reforço.

## Modelo

Este projeto adapta um MDP discreto de Pac-Man para um agente com observação
parcial. O estado interno completo contém a posição do Pac-Man, as posições
dos fantasmas, paredes, pastilhas, pílulas de poder e o temporizador. O
agente, porém, recebe somente uma janela egocêntrica `3x3` ao redor do
Pac-Man e o temporizador da pílula de poder. Os valores da grade são:

```text
#######
#P..F.#
#.#.. #
#.....#
#.###.#
#....*#
#######
```

| Valor | Celula |
| ---: | --- |
| 0 | parede |
| 1 | vazio ou casa sem item |
| 2 | pastilha |
| 3 | pílula de poder |
| 4 | fantasma |
| 5 | fantasma vulneravel |
| 6 | Pac-Man |

As ações são `cima`, `baixo`, `esquerda`, `direita` e `parar`. A ação escolhida tem
probabilidade 0.8; cada direção perpendicular tem probabilidade 0.1. Os
fantasmas se movem após o Pac-Man, perseguindo-o com probabilidade 0.6 e
escolhendo aleatoriamente uma posição válida nos demais casos. Uma posição
válida é uma celula livre, que não é uma parede.

Os índices do `action_space` correspondem a `0: cima`, `1: baixo`,
`2: esquerda`, `3: direita` e `4: parar`.

As recompensas são `-0.04` por passo, `+10` por pastilha, `+100` por pílula de
poder, `+200` por fantasma capturado e `-1000` ao ser capturado. Coletar todos
os itens encerra o episódio com vitória e bônus de `+1000`.

O episódio termina com vitória quando todas as pastilhas e pílulas de poder
são coletadas. Nesse caso, o agente recebe uma recompensa adicional de `+1000`
e `info["motivo_termino"]` recebe o valor `"vitoria"`. Se houver uma colisão
fatal no mesmo passo, a derrota tem prioridade.

O ambiente conhece o estado completo do jogo: posições, paredes, pastilhas,
fantasmas e temporizador. Por isso, sua dinâmica interna pode ser descrita
como um MDP. O agente, porém, enxerga apenas a janela local e o temporizador.
Como ele não vê todo o mapa nem todos os fantasmas, não consegue determinar
com certeza o estado real do jogo. Para o agente, portanto, o problema é um
POMDP. Essa é a principal diferença em relação ao Pac-Man totalmente
observável.

## Executar

Instale as dependencias:

```bash
python -m pip install -r requirements.txt
```

## Agentes

O arquivo `agentes.py` contém um agente SARSA tabular. A tabela guarda valores
Q para as observações locais que o agente encontra. Cada estado e formado pela
visão `3x3` e pelo timer de poder.

Para treinar e avaliar o agente contra uma política aleatória de referência:

```bash
python treinar_agentes.py --episodios 5000 --max-passos 50 --repeticoes 10 --seed 42
```

A avaliação usa ações gulosas, sem exploração, em 100 episódios separados por
treino. O script repete treino e avaliação com dez sementes e imprime média e
desvio padrão para comparar SARSA com a política aleatória.

Este exemplo inicia o ambiente e executa um episódio com ações aleatórias:

```python
import gymnasium as gym
import pacman_env

env = gym.make("PacmanPO-v0", render_mode="human")
env.action_space.seed(42)
observacao, info = env.reset(seed=42)

for _ in range(1000):
	acao = env.action_space.sample()
	observacao, recompensa, terminou, truncado, info = env.step(acao)
	env.render()

	if terminou or truncado:
		observacao, info = env.reset()

env.close()
```

## Validar o ambiente

Para verificar a interface Gymnasium da classe:

```bash
python validar_ambiente.py
```

## Escopo do experimento

Esta versão usa um mapa. Testar outros mapas também seria válido, mas seria um experimento de
generalizacão: observações locais iguais podem levar a situações globais
diferentes. Uma extensão poderia treinar e avaliar separadamente em vários
mapas ou incluir a identificação do mapa na representação do estado.

Os resultados apresentados foram obtidos com a janela local `3x3`.
