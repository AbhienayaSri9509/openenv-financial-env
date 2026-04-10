"""
Financial Decision Assistant Environment - Typed Models
========================================================
Pydantic models for the OpenEnv Financial Decision Assistant.
Defines all typed observations, actions, and rewards.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# =============================================================================
# Enums for Actions
# =============================================================================

class DecisionType(str, Enum):
    """Types of financial decisions the agent can make."""
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    RECOMMEND_INVEST = "recommend_invest"
    RECOMMEND_AVOID = "recommend_avoid"
    RECOMMEND_WAIT = "recommend_wait"


class RiskLevel(str, Enum):
    """Risk assessment levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class ConfidenceLevel(str, Enum):
    """Confidence levels for decisions."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# =============================================================================
# Financial Data Models
# =============================================================================

class StockData(BaseModel):
    """Stock market data point."""
    symbol: str = Field(..., description="Stock ticker symbol")
    price: float = Field(..., description="Current price")
    change_percent: float = Field(..., description="Percentage change")
    volume: int = Field(..., description="Trading volume")
    market_cap: Optional[float] = Field(None, description="Market capitalization")
    pe_ratio: Optional[float] = Field(None, description="Price to earnings ratio")
    dividend_yield: Optional[float] = Field(None, description="Dividend yield percentage")


class FinancialMetrics(BaseModel):
    """Company financial metrics."""
    revenue: float = Field(..., description="Annual revenue")
    profit_margin: float = Field(..., description="Profit margin percentage")
    debt_to_equity: float = Field(..., description="Debt to equity ratio")
    current_ratio: float = Field(..., description="Current ratio")
    roe: float = Field(..., description="Return on equity")


class MarketContext(BaseModel):
    """Overall market context."""
    market_trend: str = Field(..., description="Current market trend (bullish/bearish/neutral)")
    volatility_index: float = Field(..., description="Market volatility index (0-100)")
    economic_indicator: str = Field(..., description="Economic outlook")
    sector_performance: Dict[str, float] = Field(default_factory=dict, description="Sector performance")


class NewsItem(BaseModel):
    """Financial news item."""
    headline: str = Field(..., description="News headline")
    sentiment: str = Field(..., description="Sentiment (positive/negative/neutral)")
    relevance_score: float = Field(..., description="Relevance score 0-1")
    source: str = Field(..., description="News source")


# =============================================================================
# Observation Model
# =============================================================================

class FinancialObservation(BaseModel):
    """
    Complete observation state for the Financial Decision Assistant.
    This is what the agent sees at each step.
    """
    task_id: str = Field(..., description="Current task identifier")
    task_description: str = Field(..., description="Description of what the agent should do")
    difficulty: str = Field(..., description="Task difficulty: easy, medium, hard")
    
    # Financial data
    stock_data: Optional[StockData] = Field(None, description="Stock data if applicable")
    financial_metrics: Optional[FinancialMetrics] = Field(None, description="Company financials")
    market_context: Optional[MarketContext] = Field(None, description="Market context")
    news_items: List[NewsItem] = Field(default_factory=list, description="Relevant news")
    
    # Historical context
    historical_prices: List[float] = Field(default_factory=list, description="Historical price data")
    historical_volumes: List[int] = Field(default_factory=list, description="Historical volume data")
    
    # Task-specific context
    client_profile: Optional[Dict[str, Any]] = Field(None, description="Client risk profile for advisory tasks")
    portfolio: Optional[Dict[str, float]] = Field(None, description="Current portfolio holdings")
    budget: Optional[float] = Field(None, description="Available budget")
    
    # State tracking
    step_number: int = Field(0, description="Current step number")
    max_steps: int = Field(10, description="Maximum allowed steps")
    previous_actions: List[str] = Field(default_factory=list, description="Actions taken so far")
    
    # Ground truth (hidden from agent in real scenarios, used for grading)
    _correct_decision: Optional[str] = None
    _reasoning_keywords: Optional[List[str]] = None


# =============================================================================
# Action Model
# =============================================================================

class FinancialAction(BaseModel):
    """
    Action that the agent can take in the environment.
    """
    decision: DecisionType = Field(..., description="The financial decision")
    reasoning: str = Field(..., description="Explanation for the decision")
    confidence: ConfidenceLevel = Field(ConfidenceLevel.MEDIUM, description="Confidence level")
    risk_assessment: RiskLevel = Field(RiskLevel.MEDIUM, description="Risk assessment")
    
    # Optional details
    target_symbol: Optional[str] = Field(None, description="Target stock symbol")
    amount: Optional[float] = Field(None, description="Amount/quantity involved")
    price_target: Optional[float] = Field(None, description="Target price if applicable")
    stop_loss: Optional[float] = Field(None, description="Stop loss price if applicable")
    time_horizon: Optional[str] = Field(None, description="Investment time horizon")
    
    # Additional analysis
    key_factors: List[str] = Field(default_factory=list, description="Key factors in decision")
    risks_identified: List[str] = Field(default_factory=list, description="Identified risks")


# =============================================================================
# Reward Model
# =============================================================================

class FinancialReward(BaseModel):
    """
    Reward breakdown for the agent's action.
    Total reward is normalized to 0.0 - 1.0 range.
    """
    total_reward: float = Field(..., ge=0.0, le=1.0, description="Total reward score")
    
    # Component scores (each 0.0 - 1.0)
    decision_correctness: float = Field(0.0, ge=0.0, le=1.0, description="Was the decision correct?")
    reasoning_quality: float = Field(0.0, ge=0.0, le=1.0, description="Quality of reasoning")
    risk_assessment_accuracy: float = Field(0.0, ge=0.0, le=1.0, description="Accuracy of risk assessment")
    completeness: float = Field(0.0, ge=0.0, le=1.0, description="Completeness of response")
    
    # Feedback
    feedback: str = Field("", description="Textual feedback")
    partial_credit_details: Dict[str, float] = Field(default_factory=dict, description="Breakdown of partial credit")


# =============================================================================
# Info Model (returned with step)
# =============================================================================

class StepInfo(BaseModel):
    """Additional info returned with each step."""
    task_id: str = Field(..., description="Task identifier")
    step_number: int = Field(..., description="Current step")
    is_terminal: bool = Field(False, description="Whether episode is done")
    truncated: bool = Field(False, description="Whether episode was truncated")
    error: Optional[str] = Field(None, description="Error message if any")
    grader_feedback: Optional[str] = Field(None, description="Feedback from grader")


# =============================================================================
# Task Definition Model
# =============================================================================

class TaskDefinition(BaseModel):
    """Definition of a task in the environment."""
    task_id: str = Field(..., description="Unique task identifier")
    name: str = Field(..., description="Human-readable task name")
    description: str = Field(..., description="Detailed task description")
    difficulty: str = Field(..., description="Difficulty level: easy, medium, hard")
    max_steps: int = Field(10, description="Maximum steps allowed")
    
    # Expected outcomes
    correct_decision: DecisionType = Field(..., description="The correct decision")
    required_reasoning_elements: List[str] = Field(default_factory=list, description="Key reasoning elements")
    expected_risk_level: RiskLevel = Field(..., description="Expected risk assessment")
    
    # Scoring weights
    decision_weight: float = Field(0.4, description="Weight for decision correctness")
    reasoning_weight: float = Field(0.3, description="Weight for reasoning quality")
    risk_weight: float = Field(0.15, description="Weight for risk assessment")
    completeness_weight: float = Field(0.15, description="Weight for completeness")
