#!/bin/bash
set -euo pipefail

NAMESPACE="${1:-langchain}"
RELEASE="langchain"

echo "=== Eliminando LangChain PoC del namespace: $NAMESPACE ==="

helm uninstall "$RELEASE" --namespace "$NAMESPACE" 2>/dev/null || echo "Helm release not found"

# Opcional: borrar PVC
kubectl delete pvc -n "$NAMESPACE" -l "app.kubernetes.io/instance=$RELEASE" 2>/dev/null || echo "No PVCs found"

echo "=== Undeploy completado ==="
