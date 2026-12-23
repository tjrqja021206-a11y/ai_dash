#!/usr/bin/env bash
# .env를 만들고 비밀 값을 무작위로 채웁니다. 이미 있으면 건드리지 않습니다.
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then
  echo ".env가 이미 있어 그대로 둡니다."
  exit 0
fi

random() { head -c 48 /dev/urandom | base64 | tr -d '/+=\n' | cut -c1-48; }

sed -e "s|^DJANGO_SECRET_KEY=.*|DJANGO_SECRET_KEY=$(random)|" \
    -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(random)|" \
    -e "s|^GRAFANA_PASSWORD=.*|GRAFANA_PASSWORD=$(random | cut -c1-16)|" \
    .env.example > .env
chmod 600 .env
echo ".env를 만들었습니다. 휴대폰 카메라를 쓰려면 ALLOWED_CAMERAS를 채우세요."
