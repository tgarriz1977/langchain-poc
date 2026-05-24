#!/bin/bash
set -euo pipefail

NAMESPACE="${1:-langchain}"
RELEASE="langchain"

echo "=== Desplegando LangChain PoC en namespace: $NAMESPACE ==="

kubectl get namespace "$NAMESPACE" 2>/dev/null || kubectl create namespace "$NAMESPACE"

helm upgrade --install "$RELEASE" ./helm \
  --namespace "$NAMESPACE" \
  --create-namespace \
  "$@"

echo ""
echo "=== Deploy completado ==="
echo ""
echo "Para exponer via Ingress (despues del DNS):"
echo "  helm upgrade --install $RELEASE ./helm --namespace $NAMESPACE \\"
echo "    --set ingress.enabled=true"
echo "  Host: https://langchain.test.arba.gov.ar"
echo ""
echo "Test rapido (port-forward):"
echo "  kubectl -n $NAMESPACE port-forward svc/$RELEASE 8000:8000"
