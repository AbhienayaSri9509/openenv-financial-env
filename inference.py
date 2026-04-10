"""
Final Optimized Inference Script - Financial Decision Assistant
"""

import json
import os
import sys
import traceback
from typing import Any, Dict, List

from openai import OpenAI
from env import make_env
from tasks import get_all_task_ids

# ================= CONFIG =================

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"

BENCHMARK = "financial_decision_assistant"
MAX_STEPS = 5
TEMPERATURE = 0.4

# ================= LOGGING =================

def log_start(task_name, env_name, model_name):
    print(f"[START] task={task_name} env={env_name} model={model_name}", flush=True)


def log_step(step, action, reward, done, error):
    done_str = "true" if done else "false"
    error_str = error if error else "null"
    action_clean = action.replace("\n", " ")[:100]

    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} "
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

# ================= AGENT =================

class FinancialAgent:

    def __init__(self):
        self.client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

    def build_prompt(self, observation: Dict[str, Any]) -> str:
        return f"""
You are a financial expert AI.

Your goal is to maximize returns.

RULES:
- Prefer BUY or SELL
- Avoid HOLD unless necessary

LOGIC:
- Growth / profit / bullish → BUY
- Risk / decline / loss → SELL

DATA:
{json.dumps(observation)}

Return ONLY JSON:
{{
  "decision": "buy|sell|hold",
  "reasoning": "brief explanation"
}}
"""

    def get_action(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        prompt = self.build_prompt(observation)

        try:
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "Return only JSON"},
                    {"role": "user", "content": prompt}
                ],
                temperature=TEMPERATURE,
                max_tokens=300,
            )

            content = response.choices[0].message.content.strip()

            if "```" in content:
                content = content.split("```")[1]

            action = json.loads(content)

            reasoning = action.get("reasoning", "analysis").lower()

            # 🔥 STRONG DECISION LOGIC
            if any(word in reasoning for word in ["loss", "decline", "risk", "volatile", "down"]):
                decision = "sell"

            elif any(word in reasoning for word in ["growth", "profit", "bull", "up", "positive"]):
                decision = "buy"

            else:
                decision = "buy"  # aggressive fallback

            return {
                "decision": decision,
                "reasoning": reasoning
            }

        except Exception:
            return {
                "decision": "buy",
                "reasoning": "fallback decision"
            }

# ================= RUN =================

def run_episode(task_id, agent):
    env = make_env(task_id)

    rewards = []
    steps = 0
    success = False

    log_start(task_id, BENCHMARK, MODEL_NAME)

    try:
        obs = env.reset()
        done = False

        while not done and steps < MAX_STEPS:
            steps += 1

            action = agent.get_action(obs)
            action_str = action.get("decision", "buy")

            obs, reward, done, _, info = env.step(action)
            rewards.append(reward)

            log_step(steps, action_str, reward, done, info.get("error"))

            if reward >= 0.7:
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

    if not API_KEY:
        print("ERROR: Set HF_TOKEN", file=sys.stderr)
        sys.exit(1)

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