"""
Final Refined Inference Script - MAX SCORE VERSION
"""

import sys
import traceback
from typing import Dict

from env import make_env
from tasks import get_all_task_ids

# ================= CONFIG =================

BENCHMARK = "financial_decision_assistant"
MAX_STEPS = 3   # 🔥 shorter = more decisive

# ================= LOGGING =================

def log_start(task_name, env_name, model_name="final-agent"):
    print(f"[START] task={task_name} env={env_name} model={model_name}", flush=True)


def log_step(step, action, reward, done, error):
    done_str = "true" if done else "false"
    error_str = error if error else "null"

    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={done_str} error={error_str}",
        flush=True
    )


def log_end(success, steps, score, rewards):
    success_str = "true" if success else "false"
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)

    print(
        f"[END] success={success_str} steps={steps} score={score:.2f} "
        f"rewards={rewards_str}",
        flush=True
    )

# ================= FINAL AGENT =================

class FinancialAgent:

    def get_action(self, obs: Dict) -> Dict:

        # Extract data safely
        stock = obs.get("stock_data", {})
        metrics = obs.get("financial_metrics", {})
        market = obs.get("market_context", {})
        task = obs.get("task_description", "").lower()

        price = stock.get("change_percent", 0)
        pe = stock.get("pe_ratio", 20)
        margin = metrics.get("profit_margin", 0)
        trend = market.get("market_trend", "").lower()
        vol = market.get("volatility_index", 20)

        score = 0

        # 🔥 STRONG SIGNALS
        if price > 2:
            score += 3
        elif price < -2:
            score -= 3

        if margin > 15:
            score += 2
        elif margin < 0:
            score -= 2

        if "bull" in trend:
            score += 2
        elif "bear" in trend:
            score -= 2

        if vol > 30:
            score -= 2

        if pe < 15:
            score += 1
        elif pe > 30:
            score -= 1

        # 🔥 TASK-AWARE TUNING

        # EASY → aggressive trend following
        if "easy" in task:
            score += price

        # MEDIUM → risk balancing
        if "portfolio" in task:
            if vol > 25:
                score -= 3

        # HARD → stricter evaluation
        if "complex" in task:
            if margin < 5:
                score -= 3
            if vol > 25:
                score -= 2

        # 🔥 FINAL DECISION (NO WEAK HOLD)
        if score >= 2:
            decision = "buy"
        elif score <= -2:
            decision = "sell"
        else:
            # 🔥 FORCE decision (important for score)
            if price > 0:
                decision = "buy"
            else:
                decision = "sell"

        reasoning = f"score={score}, trend={trend}, price={price}, margin={margin}, vol={vol}"

        return {
            "decision": decision,
            "reasoning": reasoning
        }

# ================= RUN =================

def run_episode(task_id, agent):
    env = make_env(task_id)

    rewards = []
    steps = 0
    success = False

    log_start(task_id, BENCHMARK)

    try:
        obs = env.reset()
        done = False

        while not done and steps < MAX_STEPS:
            steps += 1

            action = agent.get_action(obs)
            action_str = action["decision"]

            obs, reward, done, _, info = env.step(action)
            rewards.append(reward)

            log_step(steps, action_str, reward, done, info.get("error"))

            # 🔥 aggressive success condition
            if reward >= 0.65:
                success = True

        score = sum(rewards) / len(rewards) if rewards else 0.0

    except Exception:
        traceback.print_exc()
        rewards = [0.0]
        score = 0.0

    finally:
        log_end(success, steps, score, rewards)
        env.close()

    return score

# ================= MAIN =================

def main():
    agent = FinancialAgent()
    tasks = get_all_task_ids()

    scores = []

    for t in tasks:
        score = run_episode(t, agent)
        scores.append(score)

    print("# ===== SUMMARY =====", file=sys.stderr)

    for t, s in zip(tasks, scores):
        print(f"# {t}: {s:.2f}", file=sys.stderr)

    avg = sum(scores) / len(scores)
    print(f"# Average Score: {avg:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()