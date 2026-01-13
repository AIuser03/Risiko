from __future__ import annotations
from typing import List, Tuple, Dict
import random

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import os
import multiprocessing as mp

from risk_env import RiskEnv
from risk_az_net import RiskAZNet
from mcts_risk import MCTS
from action_mapping import N_ACTIONS, action_to_index

StateVec = np.ndarray
PolicyVec = np.ndarray
ValueScalar = float

DEVICE = "cpu"
MAX_STEPS_PER_EPISODE = 3000
N_SIMULATIONS = 100
LR = 5e-4

TOTAL_EPISODES = 1000
EPISODES_PER_BLOCK = 10    # <-- Blockgröße = 10 Episoden
NUM_WORKERS = 10  # oder an CPU anpassen

# ---------- Kontinente für Score ----------

CONTINENTS = {
    "NA": {"terr": [0, 1, 2, 3, 4, 5, 6, 7, 8], "bonus": 5},
    "SA": {"terr": [9, 10, 11, 12], "bonus": 2},
    "EU": {"terr": [13, 14, 15, 16, 17, 18, 19], "bonus": 5},
    "AF": {"terr": [20, 21, 22, 23, 24, 25], "bonus": 3},
    "AS": {"terr": [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37], "bonus": 7},
    "AU": {"terr": [38, 39, 40, 41], "bonus": 2},
}

def compute_stats(env: RiskEnv) -> Dict[str, int]:
    s = env.state
    assert s is not None
    owners = s.owners
    troops = s.troops
    players = env.players

    stats: Dict[str, int] = {}
    for name in players:
        pid = players.index(name)
        terr_mask = (owners == pid)
        terr_cnt = int(terr_mask.sum())
        troops_cnt = int(troops[terr_mask].sum())
        stats[f"{name}_terr"] = terr_cnt
        stats[f"{name}_troops"] = troops_cnt
    return stats

def compute_continent_bonus(env: RiskEnv, player_name: str) -> int:
    s = env.state
    assert s is not None
    owners = s.owners
    players = env.players
    pid = players.index(player_name)

    bonus = 0
    for cont in CONTINENTS.values():
        terr_ids = cont["terr"]
        if all(owners[t] == pid for t in terr_ids):
            bonus += cont["bonus"]
    return bonus

# ---------- VS-RANDOM mit komplexem Timeout-Score ----------

def run_vs_random_episode(
    net: RiskAZNet,
    n_simulations: int = N_SIMULATIONS,
    temperature: float = 1.0,
    device: str = DEVICE,
) -> Tuple[List[StateVec], List[PolicyVec], ValueScalar]:
    env = RiskEnv()
    obs, info = env.reset()

    states: List[StateVec] = []
    policies: List[PolicyVec] = []

    done = False
    step_idx = 0
    aborted = False
    final_z: float = 0.0

    while not done:
        step_idx += 1
        if step_idx >= MAX_STEPS_PER_EPISODE:
            print(
                f"[VS-RANDOM] reached MAX_STEPS_PER_EPISODE={MAX_STEPS_PER_EPISODE}, aborting.",
                flush=True,
            )
            aborted = True
            break

        s = env.state
        assert s is not None
        current_player = env.players[s.current_player_idx]

        if current_player == env.lila_name:
            # NN + MCTS
            mcts = MCTS(env, net, c_puct=1.5, device=device)
            pi = mcts.run_search(n_simulations=n_simulations)

            legal_actions = env.get_legal_actions()
            legal_indices: List[Tuple[int, any]] = []
            for a in legal_actions:
                try:
                    idx = action_to_index(a)
                    legal_indices.append((idx, a))
                except ValueError:
                    continue

            masked_pi = np.zeros_like(pi, dtype=np.float32)
            if not legal_indices:
                action = ("end_phase", {})
            else:
                for idx, _ in legal_indices:
                    masked_pi[idx] = pi[idx]
                s_sum = masked_pi.sum()
                if s_sum > 0:
                    masked_pi /= s_sum
                else:
                    for idx, _ in legal_indices:
                        masked_pi[idx] = 1.0 / len(legal_indices)

                logits = np.array(
                    [masked_pi[idx] for idx, _ in legal_indices],
                    dtype=np.float32,
                )
                if temperature > 0:
                    probs = logits ** (1.0 / temperature)
                    s_sum = probs.sum()
                    if s_sum <= 0:
                        probs = np.ones_like(probs) / len(probs)
                    else:
                        probs /= s_sum
                    choice = np.random.choice(len(legal_indices), p=probs)
                else:
                    choice = int(np.argmax(logits))
                chosen_idx, action = legal_indices[choice]

            states.append(obs["flat_features"].astype(np.float32))
            policies.append(masked_pi.astype(np.float32))

        else:
            # Rot = Random
            legal_actions = env.get_legal_actions()
            action = random.choice(legal_actions)

        obs, reward, done, info = env.step(action)

        if done:
            break

    # Zielwert z bestimmen
    winner = info.get("winner", None)
    if aborted or winner is None:
        # Timeout: Score aus Gebieten, Truppen und Kontinenten
        stats = compute_stats(env)
        lila_terr = stats.get("Lila_terr", 0)
        rot_terr = stats.get("Rot_terr", 0)
        lila_troops = stats.get("Lila_troops", 0)
        rot_troops = stats.get("Rot_troops", 0)

        lila_cont = compute_continent_bonus(env, env.lila_name)
        rot_cont = compute_continent_bonus(env, "Rot")

        terr_diff = lila_terr - rot_terr
        troop_diff = lila_troops - rot_troops
        cont_diff = lila_cont - rot_cont

        # Gewichte für die Komponenten
        w1, w2, w3 = 0.5, 0.01, 0.5
        R = w1 * terr_diff + w2 * troop_diff + w3 * cont_diff

        R_max = 60.0
        final_z = max(-1.0, min(1.0, R / R_max))
    else:
        if winner == env.lila_name:
            final_z = 1.0
        else:
            final_z = -1.0

    return states, policies, final_z

# ---------- AlphaZero-Loss ----------

def alpha_zero_loss(
    net: RiskAZNet,
    batch_states: torch.Tensor,
    batch_policy_targets: torch.Tensor,
    batch_value_targets: torch.Tensor,
) -> torch.Tensor:
    policy_logits, values = net(batch_states)
    value_loss = F.mse_loss(values, batch_value_targets)
    log_probs = F.log_softmax(policy_logits, dim=-1)
    policy_loss = -torch.mean(torch.sum(batch_policy_targets * log_probs, dim=-1))
    return value_loss + policy_loss

# ---------- Multiprocessing VS-RANDOM ----------

def vs_random_worker(
    worker_id: int,
    net_state_dict,
    input_dim: int,
    n_simulations: int,
    device: str,
    episodes_per_worker: int,
    out_queue: mp.Queue,
) -> None:
    net = RiskAZNet(input_dim=input_dim, n_actions=N_ACTIONS).to(device)
    net.load_state_dict(net_state_dict)
    net.eval()

    for ep in range(episodes_per_worker):
        states, policies, z = run_vs_random_episode(
            net=net,
            n_simulations=n_simulations,
            temperature=1.0,
            device=device,
        )
        if not states:
            continue
        print(
            f"[Worker {worker_id}] finished vs-random episode {ep+1}/{episodes_per_worker} "
            f"with z={z}",
            flush=True,
        )
        out_queue.put((states, policies, z))

def generate_vs_random_parallel(
    net: RiskAZNet,
    input_dim: int,
    n_simulations: int,
    device: str,
    total_episodes: int,
    num_workers: int,
):
    mp.set_start_method("spawn", force=True)

    net_state_dict = net.state_dict()
    out_queue: mp.Queue = mp.Queue()

    episodes_per_worker = total_episodes // num_workers
    extra = total_episodes % num_workers

    procs = []
    for wid in range(num_workers):
        n_eps = episodes_per_worker + (1 if wid < extra else 0)
        if n_eps == 0:
            continue
        p = mp.Process(
            target=vs_random_worker,
            args=(
                wid,
                net_state_dict,
                input_dim,
                n_simulations,
                device,
                n_eps,
                out_queue,
            ),
        )
        p.start()
        procs.append(p)

    all_states: List[StateVec] = []
    all_policies: List[PolicyVec] = []
    all_values: List[ValueScalar] = []

    for _ in range(total_episodes):
        states, policies, z = out_queue.get()
        all_states.extend(states)
        all_policies.extend(policies)
        all_values.extend([z] * len(states))

    for p in procs:
        p.join()

    return all_states, all_policies, all_values

# ---------- Langlauf-Training vs Random (1000 Episoden, Save alle 10) ----------

def long_vs_random_training(
    total_episodes: int = TOTAL_EPISODES,
    episodes_per_block: int = EPISODES_PER_BLOCK,
    n_simulations: int = N_SIMULATIONS,
    device: str = DEVICE,
    lr: float = LR,
) -> RiskAZNet:
    env = RiskEnv()
    obs, _ = env.reset()
    input_dim = obs["flat_features"].shape[0]

    net = RiskAZNet(input_dim=input_dim, n_actions=N_ACTIONS).to(device)
    try:
        state_dict = torch.load("risk_az_latest.pth", map_location=device)
        net.load_state_dict(state_dict)
        print("[Train vs Random] Loaded existing model from risk_az_latest.pth")
    except FileNotFoundError:
        print("[Train vs Random] No existing model found, starting from scratch.")

    optimizer = optim.Adam(net.parameters(), lr=lr)

    # Anzahl Blöcke (z.B. 1000 / 10 = 100 Blöcke)
    num_blocks = total_episodes // episodes_per_block
    episodes_done = 0  # globaler Episoden-Zähler

    for block in range(num_blocks):
        print(
            f"[Train vs Random] Starting block {block+1}/{num_blocks} "
            f"({episodes_per_block} episodes)"
        )

        # Block mit genau `episodes_per_block` Episoden generieren
        all_states, all_policies, all_values = generate_vs_random_parallel(
            net=net,
            input_dim=input_dim,
            n_simulations=n_simulations,
            device=device,
            total_episodes=episodes_per_block,  # z.B. 10 pro Block
            num_workers=NUM_WORKERS,
        )

        if not all_states:
            print("[Train vs Random] Warning: no states collected in this block, skipping.")
            continue

        states_arr = np.stack(all_states, axis=0)
        policies_arr = np.stack(all_policies, axis=0)
        values_arr = np.array(all_values, dtype=np.float32)

        states_t = torch.from_numpy(states_arr).to(device)
        policies_t = torch.from_numpy(policies_arr).to(device)
        values_t = torch.from_numpy(values_arr).unsqueeze(1).to(device)

        net.train()
        optimizer.zero_grad()
        loss = alpha_zero_loss(net, states_t, policies_t, values_t)
        loss.backward()
        optimizer.step()

        # Hier wirklich um die Episoden pro Block erhöhen (z.B. +10)
        episodes_done += episodes_per_block
        print(
            f"[Train vs Random] Block {block+1}/{num_blocks}, "
            f"Episodes this block: {episodes_per_block}, "
            f"Episodes total: {episodes_done}, Loss: {loss.item():.4f}"
        )

        # alle 10 Episoden speichern  -> durch Blockgröße 10 ist das jetzt exakt "nach jedem Block"
        if episodes_done % 10 == 0:
            MODEL_PATH = "risk_az_latest.pth"
            torch.save(net.state_dict(), MODEL_PATH)
            print(f"[Save] Model saved to {MODEL_PATH} after {episodes_done} episodes")

    return net

if __name__ == "__main__":
    long_vs_random_training()
