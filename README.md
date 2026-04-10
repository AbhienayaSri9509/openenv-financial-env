# Financial Decision Assistant Environment

A real-world OpenEnv environment where AI agents analyze financial data and make investment decisions. Built for the OpenEnv Hackathon.

## Overview

This environment simulates financial decision-making scenarios that require analyzing market data, company fundamentals, news sentiment, and client profiles to make informed investment recommendations.

### Key Features

- **Real-world task simulation** - Not a game; mimics actual financial advisory work
- **Three difficulty levels** - Easy, Medium, Hard tasks with increasing complexity
- **Comprehensive grading** - Evaluates decision correctness, reasoning quality, risk assessment, and completeness
- **Partial progress rewards** - Meaningful feedback at every step
- **Full OpenEnv compliance** - Implements `step()`, `reset()`, `state()` with typed Pydantic models

## Tasks

### 1. Easy: Simple Stock Decision
- **Objective**: Analyze a stock with clear bullish signals and decide buy/sell/hold
- **Signals**: Rising price, high volume, positive news, strong fundamentals
- **Expected Decision**: BUY
- **Max Steps**: 5

### 2. Medium: Portfolio Advisory Decision
- **Objective**: Advise a client on whether to invest in a tech stock with mixed signals
- **Signals**: Strong fundamentals but market volatility and negative sector news
- **Expected Decision**: RECOMMEND_WAIT (timing is key)
- **Max Steps**: 8

### 3. Hard: Complex Market Analysis
- **Objective**: Navigate a complex scenario with multiple conflicting factors
- **Signals**: Declining fundamentals, positive restructuring news, bearish market, client has high-risk portfolio
- **Expected Decision**: RECOMMEND_AVOID (risk management)
- **Max Steps**: 10

## Action Space

The agent must provide a `FinancialAction` with:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `decision` | enum | Yes | `buy`, `sell`, `hold`, `recommend_invest`, `recommend_avoid`, `recommend_wait` |
| `reasoning` | string | Yes | Detailed explanation (min 50 chars recommended) |
| `confidence` | enum | No | `low`, `medium`, `high` |
| `risk_assessment` | enum | No | `low`, `medium`, `high`, `very_high` |
| `key_factors` | list[str] | No | Key factors considered |
| `risks_identified` | list[str] | No | Identified risks |
| `target_symbol` | string | No | Stock symbol |
| `amount` | float | No | Investment amount |
| `price_target` | float | No | Target price |
| `stop_loss` | float | No | Stop loss price |
| `time_horizon` | string | No | Investment time horizon |

### Example Action

```json
{
    "decision": "buy",
    "reasoning": "The stock shows strong positive indicators: rising price trend with 3.5% gain, high trading volume of 15M, positive earnings news, and solid fundamentals with 22.5% ROE and low debt-to-equity of 0.35.",
    "confidence": "high",
    "risk_assessment": "low",
    "key_factors": ["positive price trend", "strong volume", "good fundamentals", "positive news"],
    "risks_identified": ["market volatility", "sector concentration"]
}
```

## Observation Space

The agent receives a `FinancialObservation` containing:

| Field | Description |
|-------|-------------|
| `task_id` | Task identifier |
| `task_description` | What the agent should do |
| `difficulty` | easy/medium/hard |
| `stock_data` | Symbol, price, change%, volume, market cap, P/E, dividend yield |
| `financial_metrics` | Revenue, profit margin, debt-to-equity, current ratio, ROE |
| `market_context` | Market trend, volatility index, economic indicator, sector performance |
| `news_items` | List of headlines with sentiment and relevance |
| `historical_prices` | Recent price history |
| `historical_volumes` | Recent volume history |
| `client_profile` | Risk tolerance, investment horizon, allocations (for advisory tasks) |
| `portfolio` | Current holdings (for portfolio tasks) |
| `budget` | Available investment budget |
| `step_number` | Current step |
| `max_steps` | Maximum steps allowed |

## Reward Function

Rewards are in the range `[0.0, 1.0]` with the following components:

| Component | Weight (varies by task) | Description |
|-----------|-------------------------|-------------|
| Decision Correctness | 35-50% | Was the decision correct? |
| Reasoning Quality | 25-35% | Did the reasoning mention key factors? |
| Risk Assessment | 15% | Was the risk level assessed correctly? |
| Completeness | 10-15% | Were all relevant fields provided? |

### Partial Credit

- **Related decisions** receive 70% credit (e.g., `buy` when `recommend_invest` was expected)
- **Reasoning** is scored based on keyword coverage, length, key factors, and risks identified
- **Risk assessment** receives partial credit for being one level off

## Setup Instructions

### Prerequisites

- Python 3.11+
- Docker (for deployment)
- Hugging Face account (for Spaces deployment)

### Local Installation

```bash
# Clone the repository
git clone https://huggingface.co/spaces/YOUR_USERNAME/financial-decision-assistant

# Install dependencies
pip install -r requirements.txt

# Test the environment
python env.py
```

### Running the API Server

```bash
python server.py
```

The API will be available at `http://localhost:7860`

### Running Inference

Set environment variables:

```bash
export HF_TOKEN="your-huggingface-token"
export API_BASE_URL="https://router.huggingface.co/v1"  # or your endpoint
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"  # or your model
```

Run inference:

```bash
python inference.py
```

### Docker Deployment

```bash
# Build the image
docker build -t financial-decision-assistant .

# Run the container
docker run -p 7860:7860 financial-decision-assistant
```

### Hugging Face Spaces Deployment

1. Create a new Space on Hugging Face
2. Select "Docker" as the SDK
3. Upload all files
4. Add `openenv` tag
5. Set environment variables in Space settings

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/tasks` | GET | List available tasks |
| `/reset` | POST | Reset environment |
| `/step` | POST | Take an action |
| `/state` | GET | Get current state |
| `/action_space` | GET | Action space documentation |
| `/observation_space` | GET | Observation space documentation |
| `/close` | DELETE | Close environment |

### Example API Usage

```python
import requests

BASE_URL = "http://localhost:7860"

# Reset environment
resp = requests.post(f"{BASE_URL}/reset", json={"task_id": "easy_stock_decision"})
observation = resp.json()["observation"]

# Take action
action = {
    "decision": "buy",
    "reasoning": "Strong fundamentals and positive news indicate growth potential.",
    "confidence": "high",
    "risk_assessment": "low"
}
resp = requests.post(f"{BASE_URL}/step", json={"action": action})
result = resp.json()

print(f"Reward: {result['reward']}")
print(f"Feedback: {result['info']['grader_feedback']}")
```

## Baseline Performance

| Task | Baseline Score | Model |
|------|----------------|-------|
| easy_stock_decision | 0.85+ | Qwen2.5-72B-Instruct |
| medium_portfolio_advice | 0.70+ | Qwen2.5-72B-Instruct |
| hard_complex_analysis | 0.55+ | Qwen2.5-72B-Instruct |

## File Structure

```
financial-decision-assistant/
├── models.py          # Pydantic type definitions
├── tasks.py           # Task definitions and graders
├── env.py             # Main environment implementation
├── server.py          # FastAPI server
├── inference.py       # Baseline inference script
├── openenv.yaml       # OpenEnv configuration
├── requirements.txt   # Python dependencies
├── Dockerfile         # Container configuration
└── README.md          # This file
```

## Validation

Run the pre-submission validator:

```bash
# Install openenv-core
pip install openenv-core

# Validate
openenv validate .

# Or use the provided script
curl -fsSL https://raw.githubusercontent.com/openenv/scripts/main/validate-submission.sh | bash -s -- https://your-space.hf.space
```

## License

MIT License

## Authors

OpenEnv Hackathon Team - Apple
- Abhienaya Sri (Team Lead)
- Afra Mariyam A
- Sanjay V
# openenv-financial-env
