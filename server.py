"""
FastAPI Server for Financial Decision Assistant Environment
============================================================
Provides REST API endpoints for the OpenEnv interface.
Deployable on Hugging Face Spaces.
"""

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from env import FinancialDecisionEnv, make_env
from tasks import get_all_task_ids, TASKS

# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="Financial Decision Assistant",
    description="OpenEnv environment for financial decision-making tasks",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Global Environment Instance Storage
# =============================================================================

# Store active environment instances by session ID
# In production, use Redis or similar for distributed sessions
active_envs: Dict[str, FinancialDecisionEnv] = {}
DEFAULT_SESSION = "default"


# =============================================================================
# Request/Response Models
# =============================================================================

class ResetRequest(BaseModel):
    """Request model for reset endpoint."""
    task_id: str = "easy_stock_decision"
    session_id: str = DEFAULT_SESSION


class StepRequest(BaseModel):
    """Request model for step endpoint."""
    action: Dict[str, Any]
    session_id: str = DEFAULT_SESSION


class StateRequest(BaseModel):
    """Request model for state endpoint."""
    session_id: str = DEFAULT_SESSION


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Financial Decision Assistant",
        "version": "1.0.0",
        "description": "OpenEnv environment for financial decision-making",
        "endpoints": {
            "reset": "POST /reset - Reset environment",
            "step": "POST /step - Take an action",
            "state": "GET /state - Get current state",
            "tasks": "GET /tasks - List available tasks",
            "health": "GET /health - Health check",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint for HuggingFace Spaces."""
    return {"status": "healthy"}


@app.get("/tasks")
async def list_tasks():
    """List all available tasks."""
    return {
        "tasks": [
            {
                "id": task_id,
                "name": task.name,
                "description": task.description,
                "difficulty": task.difficulty,
                "max_steps": task.max_steps,
            }
            for task_id, task in TASKS.items()
        ]
    }


@app.post("/reset")
async def reset(request: ResetRequest):
    """
    Reset the environment and return initial observation.
    
    Args:
        request: Contains task_id and session_id
        
    Returns:
        Initial observation dictionary
    """
    task_id = request.task_id
    session_id = request.session_id
    
    # Validate task_id
    valid_tasks = get_all_task_ids()
    if task_id not in valid_tasks:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task_id: {task_id}. Valid options: {valid_tasks}"
        )
    
    # Close existing environment if any
    if session_id in active_envs:
        active_envs[session_id].close()
    
    # Create new environment
    env = make_env(task_id)
    active_envs[session_id] = env
    
    # Reset and return observation
    observation = env.reset()
    
    return {
        "observation": observation,
        "task_id": task_id,
        "session_id": session_id,
    }


@app.post("/step")
async def step(request: StepRequest):
    """
    Take an action in the environment.
    
    Args:
        request: Contains action and session_id
        
    Returns:
        Tuple of (observation, reward, terminated, truncated, info)
    """
    session_id = request.session_id
    action = request.action
    
    # Check if environment exists
    if session_id not in active_envs:
        raise HTTPException(
            status_code=400,
            detail=f"No active environment for session {session_id}. Call /reset first."
        )
    
    env = active_envs[session_id]
    
    try:
        observation, reward, terminated, truncated, info = env.step(action)
        
        return {
            "observation": observation,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
async def get_state(session_id: str = DEFAULT_SESSION):
    """
    Get the current state of the environment.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Current environment state
    """
    if session_id not in active_envs:
        raise HTTPException(
            status_code=400,
            detail=f"No active environment for session {session_id}. Call /reset first."
        )
    
    env = active_envs[session_id]
    return {"state": env.state()}


@app.get("/action_space")
async def get_action_space():
    """Get documentation of the action space."""
    env = make_env("easy_stock_decision")
    return env.get_action_space()


@app.get("/observation_space")
async def get_observation_space():
    """Get documentation of the observation space."""
    env = make_env("easy_stock_decision")
    return env.get_observation_space()


@app.delete("/close")
async def close_env(session_id: str = DEFAULT_SESSION):
    """
    Close and cleanup environment for a session.
    
    Args:
        session_id: Session identifier
    """
    if session_id in active_envs:
        active_envs[session_id].close()
        del active_envs[session_id]
        return {"status": "closed", "session_id": session_id}
    
    return {"status": "not_found", "session_id": session_id}


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 7860))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"Starting Financial Decision Assistant API on {host}:{port}")
    print(f"Documentation available at http://{host}:{port}/docs")
    
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=False,
        workers=1,
    )
