#!/usr/bin/env bash
# Domino runs this file to start the App. Apps are served on port 8888.
streamlit run app/app.py \
  --server.port 8888 \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false
