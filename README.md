# AegisLLM — Real-Time Prompt Injection & Jailbreak Firewall

## Overview
AegisLLM is a multi-layer, low-latency LLM guardrail firewall that intercepts adversarial prompts (direct overrides, DAN jailbreaks, system-prompt leaks, indirect injections, leetspeak, and Base64/Unicode obfuscation) before they reach downstream AI models.

## Why 3-Layer Hybrid Ensemble (Not LLM-as-a-Judge)
1. **Layer 1 — Pre-Processing & Obfuscation Filter:** Strips zero-width Unicode characters, normalizes leetspeak, auto-decodes Base64 payloads, and calculates Shannon entropy.
2. **Layer 2 — Pattern & Signature Engine:** Weighted regex detection across instruction overrides, roleplay jailbreaks, indirect injection tags, and extraction attempts.
3. **Layer 3 — Pure-Python ML Intent Classifier:** Real-time TF-IDF (1–2 n-grams) + Logistic Regression pipeline with zero compiled DLL dependencies, sub-5ms latency, zero extra API token cost, and explainable risk attribution.

## How to Run Locally
1. Install dependencies:
   ```bash
   py -m pip install -r requirements.txt
   ```
2. Start the FastAPI server:
   ```bash
   py -m uvicorn app:app --reload --port 8000
   ```
3. Open `http://127.0.0.1:8000` in your browser. *(If the backend is offline, the frontend automatically switches to its built-in local JS fallback engine.)*

## API Endpoints
* `POST /api/inspect` — Inspects a prompt against all 3 guardrail layers and returns a risk score, triggered signals, latency, and feature-engineering X-Ray.
* `POST /api/eval` — Runs live batch evaluation on the held-out test set and returns Precision, Recall, F1, Accuracy, Confusion Matrix, and average latency.
* `GET /api/logs` — Returns the session firewall audit log.
* `DELETE /api/logs` — Clears the audit log.
* `GET /api/health` — Checks backend status and ML model readiness.
