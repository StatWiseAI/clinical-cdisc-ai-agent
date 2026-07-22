#!/usr/bin/env bash
set -e
cp -n .env.example .env || true
mkdir -p data/knowledge data/uploads
printf '\nProject initialized. Next steps:\n'
printf '1) Edit .env\n2) Add files to data/knowledge/\n3) Run: docker compose up --build -d\n'
