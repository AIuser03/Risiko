import torch
from risk_env import RiskEnv, N_ACTIONS
from risk_az_net import RiskAZNet
from mcts import MCTS
from hahn_policy import hahn_choose_action  # <- deine Hahn-Heuristik hier importieren

DEVICE = "cpu"
MAX_STEPS_PER_EPISODE = 2000
NUM_EPISODES = 40
N_SIMULATIONS = 100
LR = 5e-4

def generate_game_vs_hahn(net: RiskAZNet):
    env = RiskEnv()
    obs, _ = env.reset()

    mcts = MCTS(net, n_simulations=N_SIMULATIONS, device=DEVICE)

    samples = []  # (state_tensor, pi_vector, current_player)
    step = 0

    done = False
    info = {}
    current_player = env.current_player  # oder aus obs / info holen

    while not done and step < MAX_STEPS_PER_EPISODE:
        if current_player == 0:
            # Spieler A: unser Netz + MCTS
            flat = obs["flat_features"]
            state_tensor = torch.tensor(flat, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            pi = mcts.get_policy(obs, player=current_player)  # shape: (N_ACTIONS,)
            action = pi.argmax().item()

            # Sample für Training speichern
            samples.append((state_tensor.detach().cpu(), pi.detach().cpu(), current_player))
        else:
            # Spieler B: Hahn-Heuristik
            action = hahn_choose_action(obs, player=current_player)

        obs, reward, done, truncated, info = env.step(action)
        step += 1
        current_player = env.current_player  # nach dem Zug aktualisieren

        if truncated:
            break

    # z aus Sicht von Spieler A (Netz)
    if done:
        winner = info.get("winner", None)
        if winner == 0:
            z = 1.0
        elif winner is None:
            z = 0.0
        else:
            z = -1.0
    else:
        # Time-Limit: z.B. als Unentschieden behandeln
        z = 0.0

    # Trainingsdaten nur für Spieler A
    train_states = []
    train_pis = []
    train_z = []

    for state_tensor, pi, player in samples:
        # player sollte immer 0 sein; falls du später beide Seiten lernst, hier vorzeichen flippen
        train_states.append(state_tensor)
        train_pis.append(pi)
        train_z.append(z)

    if len(train_states) == 0:
        return None

    states_tensor = torch.cat(train_states, dim=0)        # (T, state_dim)
    pis_tensor = torch.stack(train_pis, dim=0)            # (T, N_ACTIONS)
    z_tensor = torch.full((states_tensor.size(0), 1), z, dtype=torch.float32)

    return states_tensor, pis_tensor, z_tensor
