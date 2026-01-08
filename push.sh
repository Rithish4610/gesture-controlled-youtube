#!/bin/bash
cd "c:\Users\rithi\Desktop\gesture controlled youtube"

echo "=== Git Status ==="
git status

echo ""
echo "=== Git Log ==="
git log --oneline -3

echo ""
echo "=== Pushing to GitHub ==="
git push origin main -v

echo ""
echo "=== Push Complete ==="
git log --oneline -1
