#!/usr/bin/env bash
# Script de configuración de red del Gateway Zero Trust en Raspberry Pi 5
# Uso: sudo bash configs/setup_gateway_iptables.sh

set -euo pipefail

WAN_IF="wlan0"
LAN_IF="eth0"
MITM_PORT="8080"

echo "[1/3] Habilitando IP Forwarding en el kernel..."
sudo sysctl -w net.ipv4.ip_forward=1

echo "[2/3] Configurando NAT (MASQUERADE) en interfaz WAN (${WAN_IF})..."
sudo iptables -t nat -A POSTROUTING -o "${WAN_IF}" -j MASQUERADE

echo "[3/3] Redirigiendo tráfico HTTP/HTTPS de LAN (${LAN_IF}) hacia Mitmproxy (puerto ${MITM_PORT})..."
sudo iptables -t nat -A PREROUTING -i "${LAN_IF}" -p tcp --dport 80 -j REDIRECT --to-port "${MITM_PORT}"
sudo iptables -t nat -A PREROUTING -i "${LAN_IF}" -p tcp --dport 443 -j REDIRECT --to-port "${MITM_PORT}"

echo "[OK] Reglas de Gateway Zero Trust aplicadas correctamente."
