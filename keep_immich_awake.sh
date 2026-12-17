# Sourced by the caption jobs. The gateway idle gate stops Immich after 30 min without
# web visits and can't see these jobs, so wake it now and re-ping while the job runs.
wake_immich() {
  docker exec gateway-idle-gate python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:9090/wake?container=immich_server',timeout=240)"
}
wake_immich
( exec >/dev/null 2>&1 200>&-; while sleep 600; do wake_immich; done ) &
KEEPAWAKE=$!
trap 'kill $KEEPAWAKE 2>/dev/null' EXIT
