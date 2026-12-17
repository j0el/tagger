#!/bin/bash
# Keeps the gateway-nginx container running. Run every minute from cron.
NAME=gateway-nginx
LOG=/home/jberman/logs/nginx_watchdog.log
state=$(docker inspect -f "{{.State.Running}}" "$NAME" 2>/dev/null)
if [ "$state" != "true" ]; then
  echo "$(date "+%F %T") $NAME not running (state=${state:-missing}); starting" >> "$LOG"
  if docker start "$NAME" >> "$LOG" 2>&1; then
    echo "$(date "+%F %T") started OK" >> "$LOG"
  else
    echo "$(date "+%F %T") START FAILED" >> "$LOG"
  fi
fi
