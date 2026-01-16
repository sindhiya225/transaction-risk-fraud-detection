# Transaction Risk & Fraud Detection API Documentation

## Overview

The Transaction Risk & Fraud Detection API provides real-time risk scoring for financial transactions with explainable AI capabilities. The API is built using FastAPI and follows RESTful principles.

**Base URL:** `http://localhost:8000` (Development)  
**Production URL:** `https://api.fraud-detection.com`

## Authentication

All endpoints (except `/health`) require authentication using Bearer tokens.

```http
Authorization: Bearer prod_token_abcdef123456