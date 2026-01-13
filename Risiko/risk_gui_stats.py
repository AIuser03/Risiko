from __future__ import annotations
from typing import Dict, Any, List, Tuple

import random
import numpy as np
import torch

from risk_env import RiskEnv
from risk_az_net import RiskAZNet
from action_mapping import N_ACTIONS, action_to_index
from risk_state import NUM_TERR, TERRITORIES, ADJACENCY  # type: ignore

# ---------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------

MODEL_PATH = "risk_az_latest.pth"
DEVICE = "cpu"

N_GAMES = 100
MAX_STEPS = 10000

# ---------------------------------------------------------
# Net laden
# ---------------------------------------------------------

def load_net(device: str = "cpu") -> RiskAZNet:
    env = RiskEnv()
    obs, _ = env.reset()
    input_dim = obs["flat_features"].shape[0]
    net = RiskAZNet(input_dim=input_dim, n_actions=N_ACTIONS).to(device)
    try:
        state_dict = torch.load(MODEL_PATH, map_location=device)
        missing, unexpected = net.load_state_dict(state_dict, strict=False)
        print(f"[SIM] Model loaded from {MODEL_PATH} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
    except FileNotFoundError:
        print(f"[SIM] WARNING: {MODEL_PATH} not found, using random weights.")
    net.eval()
    return net

# ---------------------------------------------------------
# NN-Argmax-Action (ohne MCTS)
# ---------------------------------------------------------

def choose_action_policy_from_obs(
    obs: Dict[str, Any],
    env: RiskEnv,
    net: RiskAZNet,
    device: str,
) -> Any:
    flat = torch.tensor(
        obs["flat_features"],
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    with torch.no_grad():
        policy, _ = net(flat)            # shape [1, N_ACTIONS]
    policy = policy.squeeze(0).cpu().numpy()

    legal_actions = env.get_legal_actions()
    legal_indices: List[Tuple[int, Any]] = []
    for a in legal_actions:
        try:
            idx = action_to_index(a)
            legal_indices.append((idx, a))
        except ValueError:
            continue

    if not legal_indices:
        return ("end_phase", {})

    logits = np.array([policy[idx] for idx, _ in legal_indices], dtype=np.float32)
    best_local_idx = int(np.argmax(logits))   # reiner Argmax über NN
    _, best_action = legal_indices[best_local_idx]
    return best_action

# ---------------------------------------------------------
# Random-Gegner
# ---------------------------------------------------------

def choose_action_random(env: RiskEnv) -> Any:
    legal = env.get_legal_actions()
    return random.choice(legal)

# ---------------------------------------------------------
# Stats
# ---------------------------------------------------------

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

# ---------------------------------------------------------
# NN-Argmax (Lila) vs Random (Rot)
# ---------------------------------------------------------

def simulate_games():
    net = load_net(device=DEVICE)

    total_steps: List[int] = []
    winners: List[str] = []
    min_diffs: List[int] = []
    max_diffs: List[int] = []
    ever_below10: int = 0
    below10_and_win: int = 0
    avg_gain_lila_list: List[float] = []
    avg_gain_rot_list: List[float] = []

    for game_id in range(1, N_GAMES + 1):
        env = RiskEnv(max_steps=MAX_STEPS)
        obs, info = env.reset()
        done = False

        s = env.state
        assert s is not None
        owners = s.owners
        prev_owners = owners.copy()

        players = env.players
        lila_idx = players.index(env.lila_name)
        rot_idx = players.index("Rot")

        start_stats = compute_stats(env)
        start_lila_terr = start_stats.get("Lila_terr", 0)
        start_rot_terr = start_stats.get("Rot_terr", 0)

        step_count = 0
        min_diff = 999
        max_diff = -999

        lila_ever_below10 = False

        lila_attack_phases = 0
        rot_attack_phases = 0
        lila_territories_gained = 0
        rot_territories_gained = 0

        prev_phase = env.phase_str
        prev_player_idx = s.current_player_idx

        while not done and step_count < MAX_STEPS:
            step_count += 1

            s = env.state
            assert s is not None
            current_player_idx = s.current_player_idx
            current_player = env.players[current_player_idx]

            current_phase = env.phase_str
            if current_phase == "attack" and prev_phase != "attack":
                if current_player_idx == lila_idx:
                    lila_attack_phases += 1
                elif current_player_idx == rot_idx:
                    rot_attack_phases += 1

            # Lila: NN-Argmax, Rot: Random
            if current_player == env.lila_name:
                action = choose_action_policy_from_obs(obs, env, net, device=DEVICE)
            else:
                action = choose_action_random(env)

            obs, reward, done, info = env.step(action)

            s = env.state
            assert s is not None
            owners = s.owners

            newly_lila = np.sum((owners == lila_idx) & (prev_owners != lila_idx))
            newly_rot = np.sum((owners == rot_idx) & (prev_owners != rot_idx))

            lila_territories_gained += int(newly_lila)
            rot_territories_gained += int(newly_rot)
            prev_owners = owners.copy()

            stats = compute_stats(env)
            lila_terr = stats.get("Lila_terr", 0)
            rot_terr = stats.get("Rot_terr", 0)
            diff = lila_terr - rot_terr
            min_diff = min(min_diff, diff)
            max_diff = max(max_diff, diff)

            if lila_terr < 10:
                lila_ever_below10 = True

            prev_phase = current_phase
            prev_player_idx = current_player_idx

        winner = info.get("winner")
        winner_str = str(winner) if winner is not None else "None"

        total_steps.append(step_count)
        winners.append(winner_str)
        min_diffs.append(min_diff)
        max_diffs.append(max_diff)

        if lila_ever_below10:
            ever_below10 += 1
            if winner == env.lila_name:
                below10_and_win += 1

        if lila_attack_phases > 0:
            avg_gain_lila = lila_territories_gained / lila_attack_phases
        else:
            avg_gain_lila = 0.0
        if rot_attack_phases > 0:
            avg_gain_rot = rot_territories_gained / rot_attack_phases
        else:
            avg_gain_rot = 0.0

        avg_gain_lila_list.append(avg_gain_lila)
        avg_gain_rot_list.append(avg_gain_rot)

        print(
            f"[Game {game_id}] winner={winner_str}, steps={step_count}, "
            f"min_diff={min_diff}, max_diff={max_diff}, "
            f"avg_gain_lila={avg_gain_lila:.3f}, avg_gain_rot={avg_gain_rot:.3f}"
        )

    # Summary
    total_steps_arr = np.array(total_steps, dtype=np.float32)
    min_diffs_arr = np.array(min_diffs, dtype=np.float32)
    max_diffs_arr = np.array(max_diffs, dtype=np.float32)
    avg_gain_lila_arr = np.array(avg_gain_lila_list, dtype=np.float32)
    avg_gain_rot_arr = np.array(avg_gain_rot_list, dtype=np.float32)

    lila_wins = sum(1 for w in winners if w == "Lila")
    rot_wins = sum(1 for w in winners if w == "Rot")
    none_wins = sum(1 for w in winners if w not in ("Lila", "Rot"))

    print("\n==================== SUMMARY OVER "
          f"{N_GAMES} GAMES ====================")
    print(f"Lila wins: {lila_wins}, Rot wins: {rot_wins}, None/Other: {none_wins}")
    print(
        f"Avg steps: {total_steps_arr.mean():.1f} "
        f"(std={total_steps_arr.std():.1f}, "
        f"min={total_steps_arr.min()}, max={total_steps_arr.max()})"
    )
    print(
        f"Min diff (Lila-Rot): mean={min_diffs_arr.mean():.2f}, "
        f"std={min_diffs_arr.std():.2f}, "
        f"min={min_diffs_arr.min()}, max={min_diffs_arr.max()}"
    )
    print(
        f"Max diff (Lila-Rot): mean={max_diffs_arr.mean():.2f}, "
        f"std={max_diffs_arr.std():.2f}, "
        f"min={max_diffs_arr.min()}, max={max_diffs_arr.max()})"
    )
    print(
        f"Lila ever <10 territories in {ever_below10}/{N_GAMES} games; "
        f"wins after <10 = {below10_and_win}"
    )
    print(
        "Avg gain per attack phase - Lila: "
        f"mean={avg_gain_lila_arr.mean():.3f}, "
        f"std={avg_gain_lila_arr.std():.3f}"
    )
    print(
        "Avg gain per attack phase - Rot : "
        f"mean={avg_gain_rot_arr.mean():.3f}, "
        f"std={avg_gain_rot_arr.std():.3f}"
    )
    print("================================================")

if __name__ == "__main__":
    simulate_games()
