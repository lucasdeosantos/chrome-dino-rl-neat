# Chrome Dino: Treinamento e Avaliação de agentes com RL e NEAT
 
Uma adaptação do jogo do dinossauro do Chrome para treinar e avaliar agentes com PPO, DQN e NEAT. A mecânica do jogo reproduz o código original em JavaScript, incluindo o salto variável, a descida rápida, a geração dos obstáculos e a detecção de colisão.
 
## Instalação
 
```bash
git clone https://github.com/lucasdeosantos/chrome-dino-rl-neat.git
cd chrome-dino-rl-neat
 
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
 
## Jogar
 
```bash
python play.py
python play.py --scenario 2
python play.py --versus models/neat/s3/best.pkl --scenario 3
```
 
| Opção | Descrição |
|---|---|
| `--scenario [1, 2, 3, 4]` | Cenário (padrão: 4) |
| `--versus ARQUIVO`, `--vs ARQUIVO` | Joga contra um agente |
 
### Cenários
 
| Cenário | Obstáculos | Velocidade |
|---|---|---|
| 1 | Apenas cactos | 360 px/s |
| 2 | Apenas pterodáctilos | 360 px/s |
| 3 | Cactos e pterodáctilos | 360 px/s |
| 4 | Cactos e pterodáctilos (a partir de 510 px/s) | Cresce de 360 até 780 px/s |
 
O cenário 4 corresponde ao jogo original. Nos cenários 2 e 3, os pterodáctilos aparecem desde o início da partida.
 
Os cactos podem ser pequenos ou grandes e aparecem em grupos de 1 a 3 unidades (os grupos de cactos grandes só a partir de 420 px/s). Os pterodáctilos surgem em três alturas (y = 100, 75 ou 50), todas com a mesma probabilidade.
 
### Controles
 
| Tecla | Efeito |
|---|---|
| Cima / Espaço | Pular (soltar mais cedo encurta o salto) |
| Baixo | Agachar no chão ou acelerar a queda no ar |
| Enter / Espaço | Iniciar / Reiniciar |
| Esc | Sair |
 
## Ambiente de treinamento
 
O ambiente segue a interface do Gymnasium e avança em passos fixos de 1/60 s. Cada ação indica a tecla pressionada no passo:
 
| Valor | Ação |
|---|---|
| 0 | Correr (nenhuma tecla) |
| 1 | Pular (tecla de salto pressionada) |
| 2 | Agachar (seta para baixo pressionada) |
 
Mudar de ação equivale a soltar uma tecla e pressionar outra. Assim, soltar o salto depois da altura mínima encurta o pulo, e agachar no ar ativa a descida rápida. Manter uma ação equivale a manter a tecla pressionada: segurar o pulo faz o dinossauro pular de novo ao aterrissar, e segurar agachar o mantém agachado ao tocar o chão.
 
### Estrutura da observação
 
A observação é um vetor de **22 números**, composto pelo estado do dinossauro, pela velocidade do cenário, pelos dois próximos obstáculos e pelo estado do salto.
 
| Índice | Informação / Escala |
|---|---|
| 0 | Altura do dinossauro acima do chão / 150 |
| 1 | Velocidade vertical / 1000 |
| 2 | Está no chão? (0 ou 1) |
| 3 | Está agachado? (0 ou 1) |
| 4 | Velocidade do cenário / 780 |
| 5–11 | Primeiro obstáculo |
| 12–18 | Segundo obstáculo |
| 19 | Ação anterior / 2 |
| 20 | Atingiu a altura mínima do salto? (0 ou 1) |
| 21 | Está em descida rápida? (0 ou 1) |
 
A velocidade vertical é negativa enquanto o dinossauro sobe. Os índices 19 a 21 são necessários porque, com o salto variável, o efeito de uma ação depende da ação anterior.
 
### Informações de cada obstáculo
 
Cada obstáculo ocupa um bloco com a seguinte estrutura:
 
| Posição no bloco | Informação / Escala |
|---|---|
| 0 | Existe? (0 ou 1) |
| 1 | Distância horizontal em relação ao dinossauro / 600 |
| 2 | Coordenada vertical do topo / 150 |
| 3 | Largura / 100 |
| 4 | Altura / 150 |
| 5 | Velocidade relativa / 780 |
| 6 | É pterodáctilo? (0 ou 1) |
 
## Treino e Avaliação
 
O treinamento e a avaliação utilizam mapas diferentes, definidos por sementes aleatórias:
 
| Etapa | Sementes | O que faz |
|---|---|---|
| Treino | 101 em diante | PPO/DQN trocam de mapa a cada partida, NEAT usa um mapa por geração |
| Avaliação | 1–100 | Avaliação final, sem aprendizado nem exploração |
 
Cada partida termina por colisão ou ao atingir o limite de passos.
 
### Escolha do melhor modelo
 
O melhor modelo (`best.zip`/`best.pkl`) é o de maior pontuação no treino. Se mais de um modelo atingir a pontuação máxima, o mais recente vira o melhor.
 
No PPO e no DQN, `last.zip` guarda a rede ao final do treinamento. No NEAT, `last.pkl` guarda o melhor indivíduo da última geração.
 
## Treino (`train.py`)
 
```bash
python train.py --agent ppo  --scenario 1 --output models/ppo-new-model
python train.py --agent dqn  --scenario 1 --output models/dqn-new-model
python train.py --agent neat --scenario 1 --output models/neat-new-model
```
 
| Opção | Descrição |
|---|---|
| `--agent [ppo, dqn, neat]` | Algoritmo do modelo |
| `--scenario [1, 2, 3, 4]` | Cenário |
| `--output PASTA` | Pasta de saída do modelo |
| `--seed N` | Semente aleatória do algoritmo (padrão: 42) |
| `--timesteps N` | Passos do PPO/DQN (padrão: 10 milhões) |
| `--reward [r1..r9]` | Função de recompensa do PPO/DQN (padrão: r1) |
| `--generations N` | Gerações do NEAT (padrão: 100) |
| `--population N` | Tamanho da população do NEAT (padrão: 150) |
| `--max-steps N` | Limite de passos por partida (padrão: 36 mil passos = 10 minutos simulados) |
| `--stop-at-max-steps` | Encerra o treino quando um modelo atinge o limite definido em --max-steps. No NEAT, conclui a geração antes de encerrar |
| `--resume PASTA` | Continua um treino interrompido com os mesmos parâmetros |
| `--pretrained PASTA` | Novo treino a partir de um modelo do mesmo algoritmo, exige uma nova pasta de saída |
| `--render [normal\|2x\|4x\|8x]` | Visualização gráfica do treino (velocidade padrão: 2x) |
 
Hiperparâmetros do RL ficam em `src/training/config.py`, a configuração do NEAT fica em `neat_config.txt`.
 
### Funções de Recompensa
 
As funções de recompensa são definidas em `src/training/rewards.py`. O NEAT usa a pontuação da partida como *fitness* e não é afetado por `--reward`.
 
Todas as funções dão +0,1 a cada passo sobrevivido. A partir de `r2`, a colisão vale −5, e cada função acrescenta termos diferentes:
 
| Função | Termos adicionais |
|---|---|
| `r1` | Apenas +0,1 por passo, sem penalidade de colisão |
| `r2` | Colisão: −5 |
| `r3` | `r2` + obstáculo ultrapassado: +1 |
| `r4` | `r3` + cada passo pulando ou agachando: −0,01 |
| `r5` | `r2` + cada passo pulando ou agachando: −0,01 |
| `r6` | `r2` + cada passo pulando: −0,01 |
| `r7` | `r2` + pterodáctilo evitado agachando: +1 |
| `r8` | `r7` + salto desnecessário: −0,05 |
| `r9` | `r7` + obstáculo evitado pulando: +0,5 |
 
### Retomada e pré-treinamento
 
```bash
python train.py --resume models/dqn/s2/seed42
python train.py --agent dqn --pretrained models/dqn/s2/seed42/best.zip --scenario 4 --timesteps 1000000 --output models/dqn/s4/from-s2
```
 
- **Retomada** (`--resume`): permite continuar um treinamento interrompido a partir do checkpoint.
- **Pré-treinamento** (`--pretrained`): permite utilizar um modelo previamente treinado como ponto de partida para o treinamento em outro cenário.
## Avaliação (`evaluate.py`)
 
```bash
python evaluate.py --agent ppo  --model models/ppo-new-model/best.zip --scenario 1
python evaluate.py --agent neat --model models/neat-new-model/best.pkl --scenario 1 --render 4x
```
 
| Opção | Descrição |
|---|---|
| `--agent [ppo, dqn, neat]` | Algoritmo do modelo |
| `--scenario [1, 2, 3, 4]` | Cenário |
| `--model ARQUIVO` | Modelo (`best.zip`/`best.pkl` ou `last.zip`/`last.pkl`) |
| `--max-steps` | Limite de passos por partida (padrão: 36 mil passos = 10 minutos simulados) |
| `--render [normal\|2x\|4x\|8x]` | Visualização gráfica da avaliação (velocidade padrão: 2x) |
 
## Experimentos
 
```bash
python scripts/run_experiments.py
python scripts/run_rewards.py
```
 
- `run_experiments.py`: executa o treinamento e a avaliação dos algoritmos NEAT, DQN e PPO nos quatro cenários, utilizando as configurações padrão.
- `run_rewards.py`: executa o treinamento e a avaliação dos algoritmos DQN e PPO nos quatro cenários, utilizando cada uma das funções de recompensa definidas em `src/training/rewards.py` e as configurações padrão.
## Resultados e arquivos gerados
 
Em cada pasta de modelo:
 
| Arquivo | Conteúdo |
|---|---|
| `best.zip` / `best.pkl` | Melhor modelo do treino |
| `last.zip` / `last.pkl` | Modelo final de PPO/DQN ou melhor indivíduo da última geração do NEAT |
| `training_episodes.json` | Partidas de treinamento |
| `best_training.json` | Recorde de pontuação no treino |
| `training_result.json` | Resultado do treinamento |
| `run.json` | Configuração, sementes e versões |
| `effective_neat_config.txt` | Configuração do NEAT efetivamente usada |
| `checkpoint/` | Snapshots usados por `--resume` |
| `replay_buffer.pkl` | Checkpoints do RL |
| `neat-checkpoint-*` | Checkpoints do NEAT |
 
### Logs
 
Os resultados e registros de execução dos processos de treinamento e avaliação são armazenados em `results/logs/`. Durante a execução, o terminal exibe apenas o caminho do arquivo de log correspondente. Para acompanhar os logs em tempo real, utilize:
 
```bash
tail -f results/logs/<arquivo>.log
```
