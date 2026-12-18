#!/usr/bin/env bash
set -o errexit

# Build React + Vite frontend
cd frontend
npm ci
npm run build
cd ..

# Install Python ML backend dependencies
pip install --upgrade pip
pip install -r backend/requirements.txt
