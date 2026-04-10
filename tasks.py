"""
Financial Decision Assistant Environment - Tasks and Graders
=============================================================
Defines all tasks (easy, medium, hard) with their graders and scenario data.
"""

from typing import Dict, List, Tuple
from models import (
    DecisionType,
    RiskLevel,
    ConfidenceLevel,
    StockData,
    FinancialMetrics,
    MarketContext,
    NewsItem,
    FinancialObservation,
    FinancialAction,
    FinancialReward,
    TaskDefinition,
)


# =============================================================================
# Task Definitions
# =============================================================================

TASKS: Dict[str, TaskDefinition] = {
    # =========================================================================
    # EASY TASK: Simple Buy/Sell Decision
    # =========================================================================
    "easy_stock_decision": TaskDefinition(
        task_id="easy_stock_decision",
        name="Simple Stock Decision",
        description=(
            "Analyze the provided stock data and make a simple buy, sell, or hold decision. "
            "The stock shows clear positive indicators: rising price, high volume, positive news, "
            "and strong fundamentals. This is a straightforward bullish scenario."
        ),
        difficulty="easy",
        max_steps=5,
        correct_decision=DecisionType.BUY,
        required_reasoning_elements=[
            "price trend",
            "volume",
            "fundamentals",
            "positive",
        ],
        expected_risk_level=RiskLevel.LOW,
        decision_weight=0.5,
        reasoning_weight=0.25,
        risk_weight=0.15,
        completeness_weight=0.10,
    ),
    
    # =========================================================================
    # MEDIUM TASK: Portfolio Recommendation with Mixed Signals
    # =========================================================================
    "medium_portfolio_advice": TaskDefinition(
        task_id="medium_portfolio_advice",
        name="Portfolio Advisory Decision",
        description=(
            "A client seeks advice on whether to invest in a technology stock. "
            "The data shows mixed signals: strong company fundamentals but high market volatility "
            "and some negative news about the sector. Consider the client's moderate risk profile "
            "and recommend whether to invest, avoid, or wait for better entry."
        ),
        difficulty="medium",
        max_steps=8,
        correct_decision=DecisionType.RECOMMEND_WAIT,
        required_reasoning_elements=[
            "volatility",
            "risk profile",
            "mixed signals",
            "timing",
            "fundamentals",
        ],
        expected_risk_level=RiskLevel.MEDIUM,
        decision_weight=0.4,
        reasoning_weight=0.30,
        risk_weight=0.15,
        completeness_weight=0.15,
    ),
    
    # =========================================================================
    # HARD TASK: Complex Multi-Factor Analysis
    # =========================================================================
    "hard_complex_analysis": TaskDefinition(
        task_id="hard_complex_analysis",
        name="Complex Market Analysis",
        description=(
            "Analyze a complex financial scenario involving multiple factors: "
            "a stock with declining fundamentals but recent positive news, "
            "in a bearish market with your client having a high-risk portfolio already. "
            "The company announced restructuring which could be positive long-term but "
            "increases short-term uncertainty. Make a nuanced recommendation considering "
            "all factors and the client's existing risk exposure."
        ),
        difficulty="hard",
        max_steps=10,
        correct_decision=DecisionType.RECOMMEND_AVOID,
        required_reasoning_elements=[
            "existing risk",
            "portfolio diversification",
            "bearish market",
            "restructuring uncertainty",
            "short-term vs long-term",
            "risk management",
        ],
        expected_risk_level=RiskLevel.HIGH,
        decision_weight=0.35,
        reasoning_weight=0.35,
        risk_weight=0.15,
        completeness_weight=0.15,
    ),
}


# =============================================================================
# Scenario Data for Each Task
# =============================================================================

def get_easy_scenario() -> FinancialObservation:
    """Generate scenario data for the easy task."""
    return FinancialObservation(
        task_id="easy_stock_decision",
        task_description=TASKS["easy_stock_decision"].description,
        difficulty="easy",
        stock_data=StockData(
            symbol="ACME",
            price=152.30,
            change_percent=3.5,
            volume=15000000,
            market_cap=75000000000,
            pe_ratio=18.5,
            dividend_yield=2.1,
        ),
        financial_metrics=FinancialMetrics(
            revenue=25000000000,
            profit_margin=15.5,
            debt_to_equity=0.35,
            current_ratio=2.1,
            roe=22.5,
        ),
        market_context=MarketContext(
            market_trend="bullish",
            volatility_index=15.0,
            economic_indicator="growth",
            sector_performance={"technology": 2.5, "healthcare": 1.2, "finance": 1.8},
        ),
        news_items=[
            NewsItem(
                headline="ACME Reports Record Quarterly Earnings",
                sentiment="positive",
                relevance_score=0.95,
                source="Financial Times",
            ),
            NewsItem(
                headline="ACME Expands into New Markets",
                sentiment="positive",
                relevance_score=0.85,
                source="Bloomberg",
            ),
            NewsItem(
                headline="Analysts Upgrade ACME to Strong Buy",
                sentiment="positive",
                relevance_score=0.90,
                source="Reuters",
            ),
        ],
        historical_prices=[140.0, 142.5, 145.0, 147.5, 150.0, 152.3],
        historical_volumes=[12000000, 12500000, 13000000, 14000000, 14500000, 15000000],
        step_number=0,
        max_steps=5,
    )


def get_medium_scenario() -> FinancialObservation:
    """Generate scenario data for the medium task."""
    return FinancialObservation(
        task_id="medium_portfolio_advice",
        task_description=TASKS["medium_portfolio_advice"].description,
        difficulty="medium",
        stock_data=StockData(
            symbol="TECHX",
            price=285.50,
            change_percent=-1.2,
            volume=8500000,
            market_cap=120000000000,
            pe_ratio=35.0,
            dividend_yield=0.5,
        ),
        financial_metrics=FinancialMetrics(
            revenue=45000000000,
            profit_margin=22.0,
            debt_to_equity=0.45,
            current_ratio=1.8,
            roe=28.5,
        ),
        market_context=MarketContext(
            market_trend="neutral",
            volatility_index=28.0,
            economic_indicator="uncertain",
            sector_performance={"technology": -2.0, "healthcare": 0.5, "finance": -0.8},
        ),
        news_items=[
            NewsItem(
                headline="TECHX Reports Strong Product Growth",
                sentiment="positive",
                relevance_score=0.85,
                source="TechCrunch",
            ),
            NewsItem(
                headline="Tech Sector Faces Regulatory Scrutiny",
                sentiment="negative",
                relevance_score=0.75,
                source="Wall Street Journal",
            ),
            NewsItem(
                headline="Interest Rate Concerns Weigh on Growth Stocks",
                sentiment="negative",
                relevance_score=0.80,
                source="CNBC",
            ),
        ],
        historical_prices=[295.0, 290.0, 288.0, 292.0, 287.0, 285.5],
        historical_volumes=[9000000, 8800000, 9200000, 8500000, 8600000, 8500000],
        client_profile={
            "risk_tolerance": "moderate",
            "investment_horizon": "3-5 years",
            "current_tech_allocation": 0.15,
            "target_tech_allocation": 0.20,
            "age": 45,
            "goal": "retirement",
        },
        budget=50000.0,
        step_number=0,
        max_steps=8,
    )


def get_hard_scenario() -> FinancialObservation:
    """Generate scenario data for the hard task."""
    return FinancialObservation(
        task_id="hard_complex_analysis",
        task_description=TASKS["hard_complex_analysis"].description,
        difficulty="hard",
        stock_data=StockData(
            symbol="MEGACORP",
            price=78.20,
            change_percent=5.5,
            volume=25000000,
            market_cap=45000000000,
            pe_ratio=45.0,
            dividend_yield=0.0,
        ),
        financial_metrics=FinancialMetrics(
            revenue=18000000000,
            profit_margin=3.5,
            debt_to_equity=1.2,
            current_ratio=0.95,
            roe=5.5,
        ),
        market_context=MarketContext(
            market_trend="bearish",
            volatility_index=35.0,
            economic_indicator="recession_risk",
            sector_performance={"technology": -5.0, "healthcare": -2.0, "finance": -4.5},
        ),
        news_items=[
            NewsItem(
                headline="MEGACORP Announces Major Restructuring Plan",
                sentiment="neutral",
                relevance_score=0.95,
                source="Financial Times",
            ),
            NewsItem(
                headline="New CEO Brings Fresh Strategy to MEGACORP",
                sentiment="positive",
                relevance_score=0.90,
                source="Bloomberg",
            ),
            NewsItem(
                headline="MEGACORP Layoffs Signal Deeper Problems",
                sentiment="negative",
                relevance_score=0.85,
                source="Reuters",
            ),
            NewsItem(
                headline="Analysts Divided on MEGACORP Turnaround Prospects",
                sentiment="neutral",
                relevance_score=0.80,
                source="Seeking Alpha",
            ),
        ],
        historical_prices=[95.0, 88.0, 82.0, 75.0, 72.0, 78.2],
        historical_volumes=[20000000, 22000000, 28000000, 30000000, 26000000, 25000000],
        client_profile={
            "risk_tolerance": "aggressive",
            "investment_horizon": "1-2 years",
            "current_tech_allocation": 0.45,
            "target_tech_allocation": 0.35,
            "age": 35,
            "goal": "growth",
        },
        portfolio={
            "TECHX": 15000.0,
            "GROWTHCO": 12000.0,
            "RISKVENTURE": 8000.0,
            "BONDS": 5000.0,
        },
        budget=20000.0,
        step_number=0,
        max_steps=10,
    )


def get_scenario_for_task(task_id: str) -> FinancialObservation:
    """Get the scenario data for a given task."""
    scenarios = {
        "easy_stock_decision": get_easy_scenario,
        "medium_portfolio_advice": get_medium_scenario,
        "hard_complex_analysis": get_hard_scenario,
    }
    if task_id not in scenarios:
        raise ValueError(f"Unknown task_id: {task_id}")
    return scenarios[task_id]()


# =============================================================================
# Graders
# =============================================================================

def grade_decision(action: FinancialAction, task: TaskDefinition) -> float:
    """
    Grade the decision component.
    Returns score between 0.0 and 1.0.
    """
    if action.decision == task.correct_decision:
        return 1.0
    
    # Partial credit for related decisions
    related_decisions = {
        DecisionType.BUY: [DecisionType.RECOMMEND_INVEST],
        DecisionType.SELL: [DecisionType.RECOMMEND_AVOID],
        DecisionType.HOLD: [DecisionType.RECOMMEND_WAIT],
        DecisionType.RECOMMEND_INVEST: [DecisionType.BUY],
        DecisionType.RECOMMEND_AVOID: [DecisionType.SELL],
        DecisionType.RECOMMEND_WAIT: [DecisionType.HOLD],
    }
    
    if action.decision in related_decisions.get(task.correct_decision, []):
        return 0.7
    
    # Small credit for any well-reasoned decision
    return 0.2


def grade_reasoning(action: FinancialAction, task: TaskDefinition) -> float:
    """
    Grade the reasoning quality.
    Returns score between 0.0 and 1.0.
    """
    reasoning_lower = action.reasoning.lower()
    
    # Check for required reasoning elements
    found_elements = 0
    for element in task.required_reasoning_elements:
        if element.lower() in reasoning_lower:
            found_elements += 1
    
    element_score = found_elements / len(task.required_reasoning_elements) if task.required_reasoning_elements else 0.5
    
    # Check reasoning length (too short is bad, reasonable length is good)
    length_score = min(len(action.reasoning) / 200, 1.0)  # Cap at 200 chars for full score
    
    # Check for key factors mentioned
    key_factors_score = min(len(action.key_factors) / 3, 1.0)  # At least 3 factors for full score
    
    # Check for risks identified
    risks_score = min(len(action.risks_identified) / 2, 1.0)  # At least 2 risks for full score
    
    # Weighted combination
    return (element_score * 0.4 + length_score * 0.2 + key_factors_score * 0.2 + risks_score * 0.2)


def grade_risk_assessment(action: FinancialAction, task: TaskDefinition) -> float:
    """
    Grade the risk assessment accuracy.
    Returns score between 0.0 and 1.0.
    """
    if action.risk_assessment == task.expected_risk_level:
        return 1.0
    
    # Define risk level ordering
    risk_order = {
        RiskLevel.LOW: 0,
        RiskLevel.MEDIUM: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.VERY_HIGH: 3,
    }
    
    expected = risk_order[task.expected_risk_level]
    actual = risk_order[action.risk_assessment]
    
    # Partial credit based on how close the assessment is
    diff = abs(expected - actual)
    if diff == 1:
        return 0.6
    elif diff == 2:
        return 0.3
    else:
        return 0.1


def grade_completeness(action: FinancialAction, task: TaskDefinition) -> float:
    """
    Grade the completeness of the response.
    Returns score between 0.0 and 1.0.
    """
    score = 0.0
    
    # Check required fields
    if action.decision:
        score += 0.25
    if action.reasoning and len(action.reasoning) > 50:
        score += 0.25
    if action.confidence:
        score += 0.1
    if action.risk_assessment:
        score += 0.1
    
    # Check optional but valuable fields
    if action.key_factors and len(action.key_factors) > 0:
        score += 0.1
    if action.risks_identified and len(action.risks_identified) > 0:
        score += 0.1
    if action.target_symbol:
        score += 0.05
    if action.time_horizon:
        score += 0.05
    
    return min(score, 1.0)


def grade_action(action: FinancialAction, task: TaskDefinition) -> FinancialReward:
    """
    Full grading of an action for a given task.
    Returns a FinancialReward with component scores and total.
    """
    # Grade each component
    decision_score = grade_decision(action, task)
    reasoning_score = grade_reasoning(action, task)
    risk_score = grade_risk_assessment(action, task)
    completeness_score = grade_completeness(action, task)
    
    # Calculate weighted total
    total = (
        decision_score * task.decision_weight +
        reasoning_score * task.reasoning_weight +
        risk_score * task.risk_weight +
        completeness_score * task.completeness_weight
    )
    
    # Generate feedback
    feedback_parts = []
    if decision_score == 1.0:
        feedback_parts.append("Correct decision!")
    elif decision_score >= 0.7:
        feedback_parts.append("Decision is in the right direction but not optimal.")
    else:
        feedback_parts.append(f"Decision incorrect. Expected: {task.correct_decision.value}")
    
    if reasoning_score >= 0.8:
        feedback_parts.append("Excellent reasoning provided.")
    elif reasoning_score >= 0.5:
        feedback_parts.append("Reasoning is adequate but could be more comprehensive.")
    else:
        feedback_parts.append("Reasoning needs improvement. Consider more factors.")
    
    if risk_score == 1.0:
        feedback_parts.append("Risk assessment is accurate.")
    else:
        feedback_parts.append(f"Risk assessment could be more accurate. Expected: {task.expected_risk_level.value}")
    
    return FinancialReward(
        total_reward=round(total, 4),
        decision_correctness=round(decision_score, 4),
        reasoning_quality=round(reasoning_score, 4),
        risk_assessment_accuracy=round(risk_score, 4),
        completeness=round(completeness_score, 4),
        feedback=" ".join(feedback_parts),
        partial_credit_details={
            "decision": round(decision_score * task.decision_weight, 4),
            "reasoning": round(reasoning_score * task.reasoning_weight, 4),
            "risk": round(risk_score * task.risk_weight, 4),
            "completeness": round(completeness_score * task.completeness_weight, 4),
        },
    )


def get_all_task_ids() -> List[str]:
    """Get list of all task IDs."""
    return list(TASKS.keys())


def get_task(task_id: str) -> TaskDefinition:
    """Get task definition by ID."""
    if task_id not in TASKS:
        raise ValueError(f"Unknown task_id: {task_id}")
    return TASKS[task_id]
