"""
Production FastAPI Application Server for X-VitalGNN Clinical Decision Support System.
Phase N2 — Dual-Model Live Production Inference Integration.
"""

import os
import sys
import io
import json
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    VITAL_SIGNS, LOOKBACK_HOURS, PREDICTION_HORIZON, NUM_NODES,
    NODE_FEATURE_DIM, TOTAL_UNDIRECTED_EDGES, TOTAL_DIRECTED_EDGES,
    DECISION_THRESHOLD, MODEL_CHECKPOINT_PATH, RESULTS_DIR, DEVICE
)
from src.inference import run_inference, get_inference_engine
from src.inference_6h import run_inference_6h, get_inference_engine_6h
from src.calibration import get_calibrator
from backend.schemas import PredictionRequest, HealthResponse

app = FastAPI(
    title="X-VitalGNN Clinical Decision Support API",
    description="Explainable Spatio-Temporal Graph Neural Network for Early Sepsis Risk Warning",
    version="2.5.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom validation exception handler for clean error messages
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    msg = errors[0]['msg'] if errors else "Invalid request payload."
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"success": False, "error": f"Validation Error: {msg}"}
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.detail}
    )

# Pre-load production inference engines at startup
try:
    _ = get_inference_engine(device=DEVICE)
    _ = get_inference_engine_6h(device=DEVICE)
    print(f"X-VitalGNN 12h and 6h production inference engines successfully initialized on {DEVICE}.")
except Exception as e:
    print(f"Initialization notice: {e}")

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_name": "Temporal-Dynamics X-VitalGNN",
        "decision_threshold_12h": 0.02,
        "decision_threshold_6h": 0.01,
        "raw_threshold_12h": 0.36,
        "raw_threshold_6h": 0.30,
        "device": str(DEVICE),
        "checkpoint_loaded": os.path.exists(MODEL_CHECKPOINT_PATH)
    }

@app.get("/api/model-info")
def get_model_info(mode: str = "6h"):
    mode = mode.lower()
    metrics_file = os.path.join(RESULTS_DIR, "final_metrics.json" if mode == "12h" else "6h_final_metrics.json")
    final_perf = {}
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            final_perf = json.load(f)
            
    if mode == "12h":
        return {
            "model_name": "Temporal-Dynamics X-VitalGNN (12-Hour Research Model)",
            "lookback_hours": 12,
            "prediction_horizon_hours": 6,
            "nodes": 84,
            "node_features": 11,
            "undirected_edges": 329,
            "directed_pairs": 658,
            "calibrated_threshold": 0.02,
            "raw_threshold": 0.36,
            "calibration_method": "Platt Scaling (Sigmoid)",
            "vital_signs": VITAL_SIGNS,
            "final_test_performance": final_perf.get("test_evaluation", {
                "accuracy": 0.6028, "sensitivity": 0.7876, "specificity": 0.5987,
                "precision": 0.0419, "f1_score": 0.0796, "auroc": 0.7517, "auprc": 0.0652
            })
        }
    else:
        return {
            "model_name": "Temporal-Dynamics X-VitalGNN (6-Hour Production Model)",
            "lookback_hours": 6,
            "prediction_horizon_hours": 6,
            "nodes": 42,
            "node_features": 11,
            "undirected_edges": 161,
            "directed_pairs": 322,
            "calibrated_threshold": 0.01,
            "raw_threshold": 0.30,
            "calibration_method": "Platt Scaling (Sigmoid)",
            "vital_signs": VITAL_SIGNS,
            "final_test_performance": final_perf.get("final_test_evaluation", {
                "accuracy": 0.5957, "sensitivity": 0.7031, "specificity": 0.5944,
                "precision": 0.0198, "f1_score": 0.0385, "auroc": 0.7057, "auprc": 0.0376
            })
        }

HIGH_RISK_PROFILES = [
    {
        "patient_id": "DEMO-10842",
        "case_name": "Progressive Septic Tachycardia & Tachypnea",
        "data_12h": [
            {"HR": 88.0, "O2Sat": 98.0, "Temp": 37.0, "SBP": 122.0, "MAP": 82.0, "DBP": 62.0, "Resp": 16.0},
            {"HR": 90.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 120.0, "MAP": 81.0, "DBP": 61.0, "Resp": 17.0},
            {"HR": 92.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 118.0, "MAP": 80.0, "DBP": 60.0, "Resp": 17.0},
            {"HR": 95.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 115.0, "MAP": 78.0, "DBP": 58.0, "Resp": 18.0},
            {"HR": 98.0, "O2Sat": 96.0, "Temp": 37.4, "SBP": 112.0, "MAP": 76.0, "DBP": 56.0, "Resp": 19.0},
            {"HR": 102.0, "O2Sat": 96.0, "Temp": 37.6, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 20.0},
            {"HR": 105.0, "O2Sat": 95.0, "Temp": 37.8, "SBP": 108.0, "MAP": 72.0, "DBP": 52.0, "Resp": 22.0},
            {"HR": 110.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 106.0, "MAP": 70.0, "DBP": 50.0, "Resp": 24.0},
            {"HR": 115.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 104.0, "MAP": 68.0, "DBP": 48.0, "Resp": 26.0},
            {"HR": 120.0, "O2Sat": 94.0, "Temp": 38.5, "SBP": 102.0, "MAP": 66.0, "DBP": 47.0, "Resp": 28.0},
            {"HR": 124.0, "O2Sat": 93.0, "Temp": 38.7, "SBP": 100.0, "MAP": 64.0, "DBP": 46.0, "Resp": 30.0},
            {"HR": 128.0, "O2Sat": 93.0, "Temp": 38.9, "SBP": 98.0,  "MAP": 62.0, "DBP": 45.0, "Resp": 32.0}
        ]
    },
    {
        "patient_id": "DEMO-11403",
        "case_name": "Septic Shock with Acute Hypotension & Tachycardia",
        "data_12h": [
            {"HR": 94.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 114.0, "MAP": 76.0, "DBP": 56.0, "Resp": 18.0},
            {"HR": 98.0, "O2Sat": 96.0, "Temp": 37.4, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 19.0},
            {"HR": 102.0, "O2Sat": 96.0, "Temp": 37.5, "SBP": 108.0, "MAP": 72.0, "DBP": 52.0, "Resp": 20.0},
            {"HR": 106.0, "O2Sat": 95.0, "Temp": 37.8, "SBP": 104.0, "MAP": 70.0, "DBP": 50.0, "Resp": 22.0},
            {"HR": 110.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 100.0, "MAP": 68.0, "DBP": 48.0, "Resp": 23.0},
            {"HR": 114.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 98.0,  "MAP": 66.0, "DBP": 46.0, "Resp": 24.0},
            {"HR": 118.0, "O2Sat": 94.0, "Temp": 38.4, "SBP": 94.0,  "MAP": 62.0, "DBP": 44.0, "Resp": 26.0},
            {"HR": 122.0, "O2Sat": 93.0, "Temp": 38.6, "SBP": 90.0,  "MAP": 58.0, "DBP": 42.0, "Resp": 28.0},
            {"HR": 126.0, "O2Sat": 93.0, "Temp": 38.7, "SBP": 86.0,  "MAP": 56.0, "DBP": 40.0, "Resp": 30.0},
            {"HR": 130.0, "O2Sat": 92.0, "Temp": 38.8, "SBP": 82.0,  "MAP": 54.0, "DBP": 39.0, "Resp": 31.0},
            {"HR": 134.0, "O2Sat": 92.0, "Temp": 38.9, "SBP": 80.0,  "MAP": 53.0, "DBP": 38.0, "Resp": 32.0},
            {"HR": 138.0, "O2Sat": 91.0, "Temp": 39.0, "SBP": 78.0,  "MAP": 51.0, "DBP": 37.0, "Resp": 34.0}
        ]
    },
    {
        "patient_id": "DEMO-12791",
        "case_name": "Severe Pulmonary Sepsis with Hypoxemia",
        "data_12h": [
            {"HR": 86.0, "O2Sat": 97.0, "Temp": 37.3, "SBP": 120.0, "MAP": 80.0, "DBP": 60.0, "Resp": 18.0},
            {"HR": 90.0, "O2Sat": 96.0, "Temp": 37.5, "SBP": 118.0, "MAP": 79.0, "DBP": 59.0, "Resp": 20.0},
            {"HR": 95.0, "O2Sat": 95.0, "Temp": 37.7, "SBP": 116.0, "MAP": 78.0, "DBP": 58.0, "Resp": 22.0},
            {"HR": 99.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 114.0, "MAP": 76.0, "DBP": 56.0, "Resp": 24.0},
            {"HR": 104.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 112.0, "MAP": 75.0, "DBP": 55.0, "Resp": 26.0},
            {"HR": 108.0, "O2Sat": 93.0, "Temp": 38.5, "SBP": 110.0, "MAP": 73.0, "DBP": 54.0, "Resp": 28.0},
            {"HR": 112.0, "O2Sat": 92.0, "Temp": 38.7, "SBP": 108.0, "MAP": 71.0, "DBP": 52.0, "Resp": 30.0},
            {"HR": 116.0, "O2Sat": 91.0, "Temp": 38.9, "SBP": 106.0, "MAP": 69.0, "DBP": 50.0, "Resp": 32.0},
            {"HR": 120.0, "O2Sat": 90.0, "Temp": 39.0, "SBP": 104.0, "MAP": 67.0, "DBP": 48.0, "Resp": 34.0},
            {"HR": 124.0, "O2Sat": 89.0, "Temp": 39.2, "SBP": 102.0, "MAP": 65.0, "DBP": 47.0, "Resp": 36.0},
            {"HR": 127.0, "O2Sat": 88.0, "Temp": 39.3, "SBP": 100.0, "MAP": 63.0, "DBP": 46.0, "Resp": 37.0},
            {"HR": 130.0, "O2Sat": 87.0, "Temp": 39.4, "SBP": 98.0,  "MAP": 61.0, "DBP": 45.0, "Resp": 38.0}
        ]
    },
    {
        "patient_id": "DEMO-13054",
        "case_name": "Hyperthermic Systemic Infection & Circulatory Strain",
        "data_12h": [
            {"HR": 92.0, "O2Sat": 98.0, "Temp": 37.5, "SBP": 118.0, "MAP": 80.0, "DBP": 60.0, "Resp": 17.0},
            {"HR": 96.0, "O2Sat": 97.0, "Temp": 37.8, "SBP": 116.0, "MAP": 78.0, "DBP": 58.0, "Resp": 19.0},
            {"HR": 101.0, "O2Sat": 97.0, "Temp": 38.1, "SBP": 114.0, "MAP": 76.0, "DBP": 56.0, "Resp": 21.0},
            {"HR": 106.0, "O2Sat": 96.0, "Temp": 38.4, "SBP": 112.0, "MAP": 74.0, "DBP": 54.0, "Resp": 23.0},
            {"HR": 111.0, "O2Sat": 95.0, "Temp": 38.7, "SBP": 110.0, "MAP": 72.0, "DBP": 52.0, "Resp": 25.0},
            {"HR": 116.0, "O2Sat": 95.0, "Temp": 39.0, "SBP": 108.0, "MAP": 70.0, "DBP": 50.0, "Resp": 27.0},
            {"HR": 120.0, "O2Sat": 94.0, "Temp": 39.2, "SBP": 104.0, "MAP": 68.0, "DBP": 48.0, "Resp": 29.0},
            {"HR": 125.0, "O2Sat": 94.0, "Temp": 39.4, "SBP": 102.0, "MAP": 66.0, "DBP": 47.0, "Resp": 31.0},
            {"HR": 129.0, "O2Sat": 93.0, "Temp": 39.5, "SBP": 100.0, "MAP": 64.0, "DBP": 46.0, "Resp": 33.0},
            {"HR": 132.0, "O2Sat": 93.0, "Temp": 39.6, "SBP": 98.0,  "MAP": 62.0, "DBP": 45.0, "Resp": 34.0},
            {"HR": 135.0, "O2Sat": 92.0, "Temp": 39.7, "SBP": 96.0,  "MAP": 61.0, "DBP": 44.0, "Resp": 35.0},
            {"HR": 138.0, "O2Sat": 92.0, "Temp": 39.8, "SBP": 94.0,  "MAP": 60.0, "DBP": 43.0, "Resp": 36.0}
        ]
    },
    {
        "patient_id": "DEMO-10928",
        "case_name": "Geriatric Sepsis with Hypothermia & Decompensation",
        "data_12h": [
            {"HR": 82.0, "O2Sat": 96.0, "Temp": 36.6, "SBP": 115.0, "MAP": 77.0, "DBP": 57.0, "Resp": 18.0},
            {"HR": 85.0, "O2Sat": 96.0, "Temp": 36.4, "SBP": 112.0, "MAP": 75.0, "DBP": 55.0, "Resp": 19.0},
            {"HR": 89.0, "O2Sat": 95.0, "Temp": 36.2, "SBP": 110.0, "MAP": 73.0, "DBP": 53.0, "Resp": 20.0},
            {"HR": 93.0, "O2Sat": 95.0, "Temp": 36.0, "SBP": 106.0, "MAP": 70.0, "DBP": 51.0, "Resp": 21.0},
            {"HR": 97.0, "O2Sat": 94.0, "Temp": 35.8, "SBP": 103.0, "MAP": 68.0, "DBP": 49.0, "Resp": 23.0},
            {"HR": 101.0, "O2Sat": 94.0, "Temp": 35.6, "SBP": 100.0, "MAP": 66.0, "DBP": 47.0, "Resp": 24.0},
            {"HR": 105.0, "O2Sat": 93.0, "Temp": 35.5, "SBP": 96.0,  "MAP": 63.0, "DBP": 45.0, "Resp": 26.0},
            {"HR": 109.0, "O2Sat": 93.0, "Temp": 35.4, "SBP": 93.0,  "MAP": 61.0, "DBP": 43.0, "Resp": 27.0},
            {"HR": 113.0, "O2Sat": 92.0, "Temp": 35.3, "SBP": 90.0,  "MAP": 59.0, "DBP": 42.0, "Resp": 28.0},
            {"HR": 116.0, "O2Sat": 92.0, "Temp": 35.2, "SBP": 88.0,  "MAP": 57.0, "DBP": 41.0, "Resp": 29.0},
            {"HR": 119.0, "O2Sat": 91.0, "Temp": 35.1, "SBP": 85.0,  "MAP": 55.0, "DBP": 40.0, "Resp": 30.0},
            {"HR": 122.0, "O2Sat": 90.0, "Temp": 35.0, "SBP": 82.0,  "MAP": 53.0, "DBP": 39.0, "Resp": 31.0}
        ]
    }
]

LOW_RISK_PROFILES = [
    {
        "patient_id": "DEMO-10195",
        "case_name": "Physiologically Stable Normal Baseline",
        "data_12h": [
            {"HR": 72.0, "O2Sat": 99.0, "Temp": None, "SBP": 124.0, "MAP": 84.0, "DBP": 64.0, "Resp": 14.0},
            {"HR": 74.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 122.0, "MAP": 82.0, "DBP": 62.0, "Resp": 14.0},
            {"HR": 73.0, "O2Sat": 98.0, "Temp": None, "SBP": 120.0, "MAP": 81.0, "DBP": 61.0, "Resp": 15.0},
            {"HR": 75.0, "O2Sat": 99.0, "Temp": None, "SBP": 125.0, "MAP": 83.0, "DBP": 63.0, "Resp": 14.0},
            {"HR": 76.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 121.0, "MAP": 82.0, "DBP": 62.0, "Resp": 15.0},
            {"HR": 74.0, "O2Sat": 98.0, "Temp": None, "SBP": 123.0, "MAP": 82.0, "DBP": 62.0, "Resp": 14.0},
            {"HR": 75.0, "O2Sat": 99.0, "Temp": None, "SBP": 124.0, "MAP": 84.0, "DBP": 64.0, "Resp": 15.0},
            {"HR": 77.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 122.0, "MAP": 83.0, "DBP": 63.0, "Resp": 14.0},
            {"HR": 76.0, "O2Sat": 98.0, "Temp": None, "SBP": 120.0, "MAP": 81.0, "DBP": 61.0, "Resp": 15.0},
            {"HR": 74.0, "O2Sat": 99.0, "Temp": None, "SBP": 123.0, "MAP": 82.0, "DBP": 62.0, "Resp": 14.0},
            {"HR": 75.0, "O2Sat": 98.0, "Temp": 37.0, "SBP": 122.0, "MAP": 82.0, "DBP": 62.0, "Resp": 15.0},
            {"HR": 73.0, "O2Sat": 99.0, "Temp": None, "SBP": 124.0, "MAP": 83.0, "DBP": 63.0, "Resp": 14.0}
        ]
    },
    {
        "patient_id": "DEMO-10258",
        "case_name": "Post-Surgical ICU Recovery (Hemodynamically Stable)",
        "data_12h": [
            {"HR": 68.0, "O2Sat": 99.0, "Temp": 36.6, "SBP": 118.0, "MAP": 79.0, "DBP": 59.0, "Resp": 12.0},
            {"HR": 70.0, "O2Sat": 99.0, "Temp": 36.7, "SBP": 120.0, "MAP": 80.0, "DBP": 60.0, "Resp": 13.0},
            {"HR": 69.0, "O2Sat": 98.0, "Temp": 36.7, "SBP": 121.0, "MAP": 81.0, "DBP": 61.0, "Resp": 12.0},
            {"HR": 71.0, "O2Sat": 99.0, "Temp": 36.8, "SBP": 119.0, "MAP": 80.0, "DBP": 60.0, "Resp": 14.0},
            {"HR": 70.0, "O2Sat": 99.0, "Temp": 36.7, "SBP": 122.0, "MAP": 82.0, "DBP": 61.0, "Resp": 13.0},
            {"HR": 72.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 120.0, "MAP": 81.0, "DBP": 60.0, "Resp": 13.0},
            {"HR": 71.0, "O2Sat": 99.0, "Temp": 36.8, "SBP": 121.0, "MAP": 81.0, "DBP": 61.0, "Resp": 14.0},
            {"HR": 73.0, "O2Sat": 99.0, "Temp": 36.9, "SBP": 123.0, "MAP": 83.0, "DBP": 62.0, "Resp": 13.0},
            {"HR": 72.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 120.0, "MAP": 80.0, "DBP": 60.0, "Resp": 14.0},
            {"HR": 70.0, "O2Sat": 99.0, "Temp": 36.7, "SBP": 122.0, "MAP": 82.0, "DBP": 61.0, "Resp": 13.0},
            {"HR": 71.0, "O2Sat": 99.0, "Temp": 36.8, "SBP": 121.0, "MAP": 81.0, "DBP": 60.0, "Resp": 13.0},
            {"HR": 69.0, "O2Sat": 99.0, "Temp": 36.7, "SBP": 120.0, "MAP": 80.0, "DBP": 60.0, "Resp": 12.0}
        ]
    },
    {
        "patient_id": "DEMO-10431",
        "case_name": "Controlled Chronic Hypertension (Non-Septic Stable)",
        "data_12h": [
            {"HR": 72.0, "O2Sat": 98.0, "Temp": 36.7, "SBP": 140.0, "MAP": 94.0, "DBP": 74.0, "Resp": 15.0},
            {"HR": 74.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 138.0, "MAP": 93.0, "DBP": 73.0, "Resp": 16.0},
            {"HR": 73.0, "O2Sat": 97.0, "Temp": 36.8, "SBP": 142.0, "MAP": 95.0, "DBP": 75.0, "Resp": 15.0},
            {"HR": 75.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 139.0, "MAP": 94.0, "DBP": 74.0, "Resp": 16.0},
            {"HR": 74.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 141.0, "MAP": 95.0, "DBP": 75.0, "Resp": 15.0},
            {"HR": 76.0, "O2Sat": 97.0, "Temp": 36.9, "SBP": 140.0, "MAP": 94.0, "DBP": 74.0, "Resp": 16.0},
            {"HR": 73.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 138.0, "MAP": 93.0, "DBP": 73.0, "Resp": 15.0},
            {"HR": 75.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 142.0, "MAP": 96.0, "DBP": 75.0, "Resp": 16.0},
            {"HR": 74.0, "O2Sat": 97.0, "Temp": 36.8, "SBP": 139.0, "MAP": 94.0, "DBP": 74.0, "Resp": 15.0},
            {"HR": 72.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 140.0, "MAP": 94.0, "DBP": 74.0, "Resp": 16.0},
            {"HR": 73.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 138.0, "MAP": 93.0, "DBP": 73.0, "Resp": 15.0},
            {"HR": 74.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 141.0, "MAP": 95.0, "DBP": 75.0, "Resp": 16.0}
        ]
    },
    {
        "patient_id": "DEMO-10619",
        "case_name": "Young Adult ICU Trauma Observation (Optimal Physiology)",
        "data_12h": [
            {"HR": 62.0, "O2Sat": 100.0, "Temp": 36.8, "SBP": 115.0, "MAP": 77.0, "DBP": 58.0, "Resp": 13.0},
            {"HR": 64.0, "O2Sat": 100.0, "Temp": 36.9, "SBP": 116.0, "MAP": 78.0, "DBP": 59.0, "Resp": 14.0},
            {"HR": 63.0, "O2Sat": 99.0,  "Temp": 36.8, "SBP": 114.0, "MAP": 76.0, "DBP": 58.0, "Resp": 13.0},
            {"HR": 65.0, "O2Sat": 100.0, "Temp": 36.9, "SBP": 118.0, "MAP": 79.0, "DBP": 60.0, "Resp": 14.0},
            {"HR": 64.0, "O2Sat": 99.0,  "Temp": 36.8, "SBP": 115.0, "MAP": 77.0, "DBP": 58.0, "Resp": 13.0},
            {"HR": 66.0, "O2Sat": 100.0, "Temp": 37.0, "SBP": 117.0, "MAP": 79.0, "DBP": 59.0, "Resp": 14.0},
            {"HR": 63.0, "O2Sat": 100.0, "Temp": 36.9, "SBP": 116.0, "MAP": 78.0, "DBP": 58.0, "Resp": 13.0},
            {"HR": 65.0, "O2Sat": 99.0,  "Temp": 36.9, "SBP": 115.0, "MAP": 77.0, "DBP": 58.0, "Resp": 14.0},
            {"HR": 64.0, "O2Sat": 100.0, "Temp": 36.8, "SBP": 118.0, "MAP": 79.0, "DBP": 60.0, "Resp": 13.0},
            {"HR": 66.0, "O2Sat": 100.0, "Temp": 37.0, "SBP": 117.0, "MAP": 78.0, "DBP": 59.0, "Resp": 14.0},
            {"HR": 63.0, "O2Sat": 99.0,  "Temp": 36.9, "SBP": 116.0, "MAP": 78.0, "DBP": 58.0, "Resp": 13.0},
            {"HR": 65.0, "O2Sat": 100.0, "Temp": 36.8, "SBP": 115.0, "MAP": 77.0, "DBP": 58.0, "Resp": 14.0}
        ]
    },
    {
        "patient_id": "DEMO-10784",
        "case_name": "Cardiopulmonary Monitoring (Stable Extubation Weaning)",
        "data_12h": [
            {"HR": 78.0, "O2Sat": 97.0, "Temp": 37.0, "SBP": 125.0, "MAP": 84.0, "DBP": 64.0, "Resp": 16.0},
            {"HR": 80.0, "O2Sat": 97.0, "Temp": 37.1, "SBP": 126.0, "MAP": 85.0, "DBP": 65.0, "Resp": 17.0},
            {"HR": 79.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 124.0, "MAP": 83.0, "DBP": 63.0, "Resp": 16.0},
            {"HR": 81.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 127.0, "MAP": 86.0, "DBP": 65.0, "Resp": 17.0},
            {"HR": 80.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 125.0, "MAP": 84.0, "DBP": 64.0, "Resp": 16.0},
            {"HR": 82.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 128.0, "MAP": 86.0, "DBP": 66.0, "Resp": 18.0},
            {"HR": 79.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 126.0, "MAP": 85.0, "DBP": 64.0, "Resp": 16.0},
            {"HR": 81.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 127.0, "MAP": 86.0, "DBP": 65.0, "Resp": 17.0},
            {"HR": 80.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 125.0, "MAP": 84.0, "DBP": 64.0, "Resp": 16.0},
            {"HR": 82.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 126.0, "MAP": 85.0, "DBP": 65.0, "Resp": 17.0},
            {"HR": 79.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 124.0, "MAP": 83.0, "DBP": 63.0, "Resp": 16.0},
            {"HR": 80.0, "O2Sat": 98.0, "Temp": 37.0, "SBP": 125.0, "MAP": 84.0, "DBP": 64.0, "Resp": 16.0}
        ]
    }
]

@app.get("/api/demo-data/{risk_type}")
def get_demo_data(risk_type: str, mode: str = "6h", index: int = 0):
    risk_type = risk_type.lower()
    mode = mode.lower()
    
    profiles = HIGH_RISK_PROFILES if "high" in risk_type else LOW_RISK_PROFILES
    selected_profile = profiles[index % len(profiles)]
    raw_12h = selected_profile["data_12h"]
    patient_id = selected_profile["patient_id"]
    case_name = selected_profile["case_name"]

    if mode == "6h":
        raw_selected = raw_12h[-6:]
        time_labels = ["T-5", "T-4", "T-3", "T-2", "T-1", "T"]
    else:
        raw_selected = raw_12h
        time_labels = [f"T-{11 - t}" if t < 11 else "T" for t in range(12)]

    observations = []
    for idx, r in enumerate(raw_selected):
        item = {**r, "Hour": time_labels[idx]}
        observations.append(item)

    return {
        "status": "success",
        "demo_label": "DEMONSTRATION DATA (Synthetic Profile)",
        "case_name": case_name,
        "case_index": index % len(profiles),
        "total_cases": len(profiles),
        "risk_type": risk_type,
        "mode": mode,
        "patient_id": patient_id,
        "vitals": observations,
        "observations": observations
    }

@app.post("/api/predict")
async def predict_sepsis(request: PredictionRequest):
    # Support both 'vitals' and 'observations'
    raw_vitals = request.vitals if request.vitals is not None else request.observations
    if raw_vitals is None or len(raw_vitals) == 0:
        raise HTTPException(
            status_code=400,
            detail="Request missing 'vitals' or 'observations' list."
        )

    # 1. Determine model mode & validate row count
    model_mode = request.model.lower() if request.model else ("6h" if len(raw_vitals) == 6 else "12h")
    expected_rows = 6 if model_mode == "6h" else 12

    if len(raw_vitals) != expected_rows:
        raise HTTPException(
            status_code=400,
            detail=f"Exactly {expected_rows} hourly observations are required for the {model_mode}-hour model."
        )

    # 2. Extract into DataFrame & validate vital fields
    rows = []
    for r in raw_vitals:
        row_dict = {
            'HR': r.HR, 'O2Sat': r.O2Sat, 'Temp': r.Temp,
            'SBP': r.SBP, 'MAP': r.MAP, 'DBP': r.DBP, 'Resp': r.Resp
        }
        rows.append(row_dict)

    df_input = pd.DataFrame(rows)

    # 3. Check for infinite values
    numeric_vals = df_input.values.astype(np.float64)
    if np.isinf(numeric_vals).any():
        raise HTTPException(
            status_code=400,
            detail="Input contains infinite (inf / -inf) values, which are not allowed."
        )

    # 4. Check for target leakage
    if 'SepsisLabel' in df_input.columns:
        raise HTTPException(
            status_code=400,
            detail="Target column 'SepsisLabel' is strictly prohibited during inference."
        )

    # 5. Metadata handling (isolate Patient_ID)
    if request.patient_id is not None:
        try:
            df_input['Patient_ID'] = int(request.patient_id)
        except (ValueError, TypeError):
            df_input['Patient_ID'] = str(request.patient_id)

    # 6. Execute Genuine Production Inference Engine
    try:
        if model_mode == "6h":
            raw_result = run_inference_6h(df_input, explain=request.explain)
        else:
            raw_result = run_inference(df_input, explain=request.explain)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference engine error: {str(e)}")

    # 7. Apply Phase O Platt Calibration Layer
    calibrator = get_calibrator(model_mode)
    raw_prob = float(raw_result['risk_probability'])
    cal_prob = float(calibrator.calibrate_probability(raw_prob))
    cal_threshold = float(calibrator.calibrated_threshold)
    raw_threshold = float(calibrator.raw_threshold)

    is_high_risk = bool(cal_prob >= cal_threshold)

    # 8. Calculate Missingness Stats
    total_measurements = expected_rows * 7
    missing_count = int(np.isnan(numeric_vals).sum())
    observed_count = total_measurements - missing_count

    # 9. Trends extraction (convert NaNs to None for strict JSON compliance)
    trends = {
        v: [None if (pd.isna(x) or np.isnan(x)) else float(x) for x in df_input[v]]
        for v in VITAL_SIGNS
    }

    # 10. Safe explainability extraction & label harmonization
    exp_data = raw_result.get('explainability') or {}
    mat_raw = exp_data.get(
        'attribution_matrix_12x7' if model_mode == '12h' else 'attribution_matrix_6x7', []
    )
    if isinstance(mat_raw, dict) and 'matrix' in mat_raw:
        node_attr_matrix = mat_raw['matrix']
    elif isinstance(mat_raw, list):
        node_attr_matrix = mat_raw
    else:
        node_attr_matrix = []

    time_keys_expected = ["T-5", "T-4", "T-3", "T-2", "T-1", "T"] if model_mode == "6h" else [
        "T-11", "T-10", "T-9", "T-8", "T-7", "T-6", "T-5", "T-4", "T-3", "T-2", "T-1", "T"
    ]
    raw_temp_attr = raw_result.get('temporal_attribution', exp_data.get('temporal_attribution', {}))
    formatted_temp_attr = {}
    if isinstance(raw_temp_attr, dict):
        raw_vals = list(raw_temp_attr.values())
        for idx, k in enumerate(time_keys_expected):
            if idx < len(raw_vals):
                formatted_temp_attr[k] = float(raw_vals[idx])
            else:
                formatted_temp_attr[k] = float(raw_temp_attr.get(k, 0.0))
    else:
        formatted_temp_attr = {k: 0.0 for k in time_keys_expected}

    raw_top_nodes = raw_result.get('top_nodes', exp_data.get('top_nodes', []))
    formatted_top_nodes = []
    for n in raw_top_nodes:
        node_copy = dict(n)
        if 'Node Index' in node_copy:
            idx = int(node_copy['Node Index'])
            t_idx = idx // 7
            v_idx = idx % 7
            if t_idx < len(time_keys_expected):
                node_copy['Time'] = time_keys_expected[t_idx]
            if v_idx < len(VITAL_SIGNS):
                node_copy['Vital Sign'] = VITAL_SIGNS[v_idx]
        if 'Node Importance' in node_copy and isinstance(node_copy['Node Importance'], (float, int)):
            node_copy['Node Importance'] = f"{float(node_copy['Node Importance']):.4f}"
        formatted_top_nodes.append(node_copy)

    response_payload = {
        "success": True,
        "patient_id": request.patient_id,
        "model": {
            "name": "Temporal-Dynamics X-VitalGNN (6-Hour Production)" if model_mode == "6h" else "Temporal-Dynamics X-VitalGNN (12-Hour Research)",
            "lookback_hours": expected_rows,
            "prediction_horizon_hours": 6,
            "nodes": 42 if model_mode == "6h" else 84,
            "node_features": 11,
            "undirected_edges": 161 if model_mode == "6h" else 329,
            "directed_pairs": 322 if model_mode == "6h" else 658,
            "calibrated_threshold": cal_threshold,
            "raw_threshold": raw_threshold,
            "calibration_method": "Platt Scaling (Sigmoid)"
        },
        "prediction": {
            "calibrated_probability": cal_prob,
            "calibrated_percentage": round(cal_prob * 100.0, 2),
            "calibrated_threshold": cal_threshold,
            "raw_probability": raw_prob,
            "raw_percentage": round(raw_prob * 100.0, 2),
            "raw_threshold": raw_threshold,
            "risk_probability": cal_prob,
            "risk_percentage": round(cal_prob * 100.0, 2),
            "status": "HIGH RISK" if is_high_risk else "LOW RISK",
            "risk_category": "Early Sepsis Warning" if is_high_risk else "Physiologically Stable",
            "advance_warning": "6-HOUR ADVANCE WARNING",
            "threshold": cal_threshold,
            "calibration_method": "Platt Scaling (Sigmoid)",
            "clinical_guidance": (
                "The model detected a higher predicted risk pattern within the supplied trajectory and crossed the locked decision threshold."
                if is_high_risk else
                "The model did not cross the locked decision threshold for the supplied trajectory."
            )
        },
        "input_summary": {
            "hours_received": expected_rows,
            "vitals_monitored": 7,
            "total_measurements": total_measurements,
            "observed_measurements": observed_count,
            "missing_measurements": missing_count,
            "data_quality_note": "Missing measurements are handled by the production preprocessing pipeline."
        },
        "trends": trends,
        "explainability": {
            "available": bool(request.explain and ('explainability' in raw_result and raw_result['explainability'] is not None)),
            "top_nodes": formatted_top_nodes,
            "top_features": raw_result.get('top_features', exp_data.get('top_features', [])),
            "top_edges": exp_data.get('top_edges', []),
            "temporal_attribution": formatted_temp_attr,
            "vital_attribution": raw_result.get('vital_attribution', exp_data.get('vital_attribution', {})),
            "feature_attribution": exp_data.get('feature_importance', {}),
            "node_importance": exp_data.get('node_importance', []),
            "node_attribution_matrix": node_attr_matrix,
            "missingness_contribution": exp_data.get('feature_importance', {}).get('Missingness Mask', 0.0),
            "natural_language_explanation": exp_data.get('natural_language_explanation', '')
        },
        "disclaimer": "Research and decision-support prototype. Not a certified clinical diagnostic device and should not replace professional medical judgment."
    }


    return JSONResponse(content=response_payload)


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        if len(df) not in [6, 12]:
            raise HTTPException(
                status_code=400,
                detail=f"CSV must contain exactly 6 or 12 rows, got {len(df)}."
            )
            
        missing_vitals = [v for v in VITAL_SIGNS if v not in df.columns]
        if missing_vitals:
            raise HTTPException(
                status_code=400,
                detail=f"CSV missing required columns: {missing_vitals}. Expected: {VITAL_SIGNS}"
            )
            
        if 'SepsisLabel' in df.columns:
            raise HTTPException(status_code=400, detail="Column 'SepsisLabel' detected. Ground truth prohibited.")
            
        clean_df = df[VITAL_SIGNS].copy()
        for col in VITAL_SIGNS:
            clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce')
            
        patient_id = int(df['Patient_ID'].iloc[0]) if 'Patient_ID' in df.columns else None
        
        observations = []
        num_rows = len(clean_df)
        for idx, row in clean_df.iterrows():
            obs = {v: (None if pd.isna(row[v]) else float(row[v])) for v in VITAL_SIGNS}
            obs['Hour'] = f"T-{17-idx}h" if num_rows == 12 else f"T-{11-idx}h"
            observations.append(obs)
            
        return {
            "status": "success",
            "filename": file.filename,
            "mode": "12h" if num_rows == 12 else "6h",
            "patient_id": patient_id,
            "vitals": observations,
            "observations": observations
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def serve_index():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "X-VitalGNN Backend Active."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
