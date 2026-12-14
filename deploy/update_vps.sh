#!/usr/bin/env bash
set -e

cd /var/www/sorta
echo "=== Menarik update terbaru dari GitHub (main) ==="
git pull origin main

# Pastikan mtime artefak ONNX >= .keras agar WastePredictor memprioritaskan ONNX Runtime
if [ -f models/sortara_model.onnx ]; then
    touch models/sortara_model.onnx
fi

echo "=== Memperbarui dependensi Python ==="
mkdir -p /var/www/sorta/tmp
TMPDIR=/var/www/sorta/tmp ./.venv/bin/pip install --no-cache-dir -r requirements.txt

echo "=== Merestart service SORTARA ==="
sudo systemctl restart sorta
sudo systemctl status sorta --no-pager
