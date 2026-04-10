"""
Financial Decision Assistant Environment
=========================================
Main OpenEnv environment implementation.
Implements the standard OpenEnv API: step(), reset(), state()
"""

import json
from typing import Any, Dict, Optional, Tuple

from pydantic import ValidationError

from models import (
    DecisionType,
    RiskLevel,
    ConfidenceLevel,
    FinancialObservation,
    FinancialAction,
    FinancialReward,
    StepInfo,
)
from tasks import (
    TASKS,
    get_scenario_for_task,
    get_task,
    get_all_task_ids,
    grade_action,
)


class FinancialDecisionEnv:
    """
    Financial Decision Assistant Environment for OpenEnv.
    
    An AI agent analyzes financial data and makes investment decisions.
    The environment provides realistic financial scenarios with varying
    complexity and rewards agents based on decision quality.
    
    Tasks:
    - easy_stock_decision: Simple buy/sell/hold decision with clear signals
    - medium_portfolio_advice: Mixed signals requiring nuanced analysis
    - hard_complex_analysis: Complex multi-factor scenario
    """
    
    def __init__(self, task_id: str = "easy_stock_decision"):
        """
        Initialize the environment.
        
        Args:
            task_id: The task to run. One of: easy_stock_decision,
                     medium_portfolio_advice, hard_complex_analysis
        """
        if task_id not in TASKS:
            raise ValueError(
                f"Invalid task_id: {task_id}. "
                f"Valid options: {list(TASKS.keys())}"
            )
        
        self.task_id = task_id
        self.task = get_task(task_id)
        self._observation: Optional[FinancialObservation] = None
        self._done: bool = False
        self._truncated: bool = False
        self._total_reward: float = 0.0
        self._rewards_history: list = []
        self._last_reward: Optional[FinancialReward] = None
        self._last_action_error: Optional[str] = None
        
    def reset(self) -> Dict[str, Any]:
        """
        Reset the environment and return initial observation.
        
        Returns:
            Initial observation as a dictionary.
        """
        self._observation = get_scenario_for_task(self.task_id)
        self._done = False
        self._truncated = False
        self._total_reward = 0.0
        self._rewards_history = []
        self._last_reward = None
        self._last_action_error = None
        
        return self._observation.model_dump()
    
    def step(
        self, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            action: Action dictionary containing decision, reasoning, etc.
        
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self._observation is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        if self._done or self._truncated:
            raise RuntimeError("Episode has ended. Call reset() to start a new episode.")
        
        # Parse and validate action
        try:
            parsed_action = FinancialAction(**action)
            self._last_action_error = None
        except ValidationError as e:
            # Invalid action format - give minimal reward and continue
            self._last_action_error = str(e)
            reward = 0.0
            self._rewards_history.append(reward)
            self._observation.step_number += 1
            self._observation.previous_actions.append(f"INVALID: {str(action)[:100]}")
            
            # Check if max steps reached
            if self._observation.step_number >= self._observation.max_steps:
                self._truncated = True
            
            info = StepInfo(
                task_id=self.task_id,
                step_number=self._observation.step_number,
                is_terminal=self._done,
                truncated=self._truncated,
                error=self._last_action_error,
                grader_feedback="Invalid action format",
            )
            
            return (
                self._observation.model_dump(),
                reward,
                self._done,
                self._truncated,
                info.model_dump(),
            )
        
        # Grade the action
        reward_result = grade_action(parsed_action, self.task)
        self._last_reward = reward_result
        reward = reward_result.total_reward
        self._total_reward += reward
        self._rewards_history.append(reward)
        
        # Update observation
        self._observation.step_number += 1
        self._observation.previous_actions.append(
            f"{parsed_action.decision.value}: {parsed_action.reasoning[:50]}..."
        )
        
        # Episode terminates after one valid action (single-step task)
        # This is appropriate for decision-making tasks
        self._done = True
        
        # Check for truncation (max steps)
        if self._observation.step_number >= self._observation.max_steps:
            self._truncated = True
        
        info = StepInfo(
            task_id=self.task_id,
            step_number=self._observation.step_number,
            is_terminal=self._done,
            truncated=self._truncated,
            error=None,
            grader_feedback=reward_result.feedback,
        )
        
        return (
            self._observation.model_dump(),
            reward,
            self._done,
            self._truncated,
            info.model_dump(),
        )
    
    def state(self) -> Dict[str, Any]:
        """
        Return the current state of the environment.
        
        Returns:
            Dictionary containing full environment state.
        """
        return {
            "task_id": self.task_id,
            "task_name": self.task.name,
            "task_description": self.task.description,
            "difficulty": self.task.difficulty,
            "observation": self._observation.model_dump() if self._observation else None,
            "done": self._done,
            "truncated": self._truncated,
            "total_reward": self._total_reward,
            "rewards_history": self._rewards_history,
            "last_reward": self._last_reward.model_dump() if self._last_reward else None,
            "last_action_error": self._last_action_error,
            "step_number": self._observation.step_number if self._observation else 0,
            "max_steps": self.task.max_steps,
        }
    
    def close(self) -> None:
        """Clean up environment resources."""
        self._observation = None
        self._done = True
    
    def get_action_space(self) -> Dict[str, Any]:
        """
        Return documentation of the action space.
        
        Returns:
            Dictionary describing valid actions.
        """
        return {
            "type": "FinancialAction",
            "required_fields": {
                "decision": {
                    "type": "enum",
                    "values": [d.value for d in DecisionType],
                    "description": "The financial decision to make",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Explanation for the decision (min 50 chars recommended)",
                },
            },
            "optional_fields": {
                "confidence": {
                    "type": "enum",
                    "values": [c.value for c in ConfidenceLevel],
                    "default": "medium",
                },
                "risk_assessment": {
                    "type": "enum",
                    "values": [r.value for r in RiskLevel],
                    "default": "medium",
                },
                "target_symbol": {"type": "string", "description": "Stock symbol"},
                "amount": {"type": "float", "description": "Investment amount"},
                "price_target": {"type": "float", "description": "Target price"},
                "stop_loss": {"type": "float", "description": "Stop loss price"},
                "time_horizon": {"type": "string", "description": "Investment horizon"},
                "key_factors": {
                    "type": "list[string]",
                    "description": "Key factors in decision",
                },
                "risks_identified": {
                    "type": "list[string]",
                    "description": "Identified risks",
                },
            },
        }
    
    def get_observation_space(self) -> Dict[str, Any]:
        """
        Return documentation of the observation space.
        
        Returns:
            Dictionary describing observations.
        """
        return {
            "type": "FinancialObservation",
            "fields": {
                "task_id": "string - Task identifier",
                "task_description": "string - What the agent should do",
                "difficulty": "string - easy/medium/hard",
                "stock_data": {
                    "symbol": "string",
                    "price": "float",
                    "change_percent": "float",
                    "volume": "int",
                    "market_cap": "float",
                    "pe_ratio": "float",
                    "dividend_yield": "float",
                },
                "financial_metrics": {
                    "revenue": "float",
                    "profit_margin": "float",
                    "debt_to_equity": "float",
                    "current_ratio": "float",
                    "roe": "float",
                },
                "market_context": {
                    "market_trend": "string",
                    "volatility_index": "float",
                    "economic_indicator": "string",
                    "sector_performance": "dict[string, float]",
                },
                "news_items": "list of {headline, sentiment, relevance_score, source}",
                "historical_prices": "list[float]",
                "historical_volumes": "list[int]",
                "client_profile": "dict - Client info for advisory tasks",
                "portfolio": "dict - Current holdings",
                "budget": "float - Available budget",
                "step_number": "int - Current step",
                "max_steps": "int - Maximum steps allowed",
            },
        }
    
    @staticmethod
    def available_tasks() -> Dict[str, Dict[str, Any]]:
        """
        Return information about all available tasks.
        
        Returns:
            Dictionary mapping task IDs to task information.
        """
        return {
            task_id: {
                "name": task.name,
                "description": task.description,
                "difficulty": task.difficulty,
                "max_steps": task.max_steps,
            }
            for task_id, task in TASKS.items()
        }


# =============================================================================
# Factory function for OpenEnv compatibility
# =============================================================================

def make_env(task_id: str = "easy_stock_decision") -> FinancialDecisionEnv:
    """
    Factory function to create environment instance.
    
    Args:
        task_id: Task to run
        
    Returns:
        FinancialDecisionEnv instance
    """
    return FinancialDecisionEnv(task_id=task_id)


# =============================================================================
# Main entry point for testing
# =============================================================================

if __name__ == "__main__":
    # Quick test of the environment
    print("=== Financial Decision Assistant Environment ===\n")
    
    # List available tasks
    print("Available Tasks:")
    for task_id, info in FinancialDecisionEnv.available_tasks().items():
        print(f"  - {task_id}: {info['name']} ({info['difficulty']})")
    
    print("\n--- Testing Easy Task ---")
    env = make_env("easy_stock_decision")
    obs = env.reset()
    print(f"Task: {obs['task_description'][:100]}...")
    print(f"Stock: {obs['stock_data']['symbol']} @ ${obs['stock_data']['price']}")
    
    # Take a sample action
    action = {
        "decision": "buy",
        "reasoning": "The stock shows strong positive indicators: rising price trend, high trading volume, positive news coverage, and solid fundamentals with good profit margins and low debt.",
        "confidence": "high",
        "risk_assessment": "low",
        "key_factors": ["positive price trend", "strong volume", "good fundamentals"],
        "risks_identified": ["market volatility", "sector exposure"],
    }
    
    obs, reward, done, truncated, info = env.step(action)
    print(f"\nReward: {reward:.2f}")
    print(f"Feedback: {info['grader_feedback']}")
    print(f"Done: {done}")
    
    env.close()
    print("\n=== Test Complete ===")
