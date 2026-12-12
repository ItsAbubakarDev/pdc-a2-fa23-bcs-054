#!/usr/bin/env bash
# Prepare an Ubuntu 22.04-26.04 cloud VM for the app + Jenkins.  Run:  sudo bash tools/vm_setup.sh
# Open inbound ports in the cloud firewall / security group: 22 (SSH), 8080 (Jenkins), 8000 (app).
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

# swap (default 4 GB): Jenkins + the app + docker build of a PyTorch image need headroom on a 4 GB VM.
# Needs a disk of 20 GB or more; use SWAP_GB=0 on a small disk.
SWAP_GB="${SWAP_GB:-4}"
if [ "$SWAP_GB" -gt 0 ] && ! swapon --show | grep -q .; then
  fallocate -l "${SWAP_GB}G" /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ca-certificates curl git python3 python3-venv fontconfig
apt-get install -y openjdk-21-jre-headless || apt-get install -y default-jre-headless

# Docker Engine (Docker's script; Ubuntu's own packages if the release is not supported yet)
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sh || apt-get install -y docker.io docker-buildx
fi

# Jenkins LTS (2026 repository signing key)
mkdir -p /etc/apt/keyrings
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key -o /etc/apt/keyrings/jenkins-keyring.asc
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y jenkins
usermod -aG docker jenkins

# Kaggle CLI in its own venv, available to Jenkins as /usr/local/bin/kaggle
python3 -m venv /opt/kaggle
/opt/kaggle/bin/pip install --quiet --upgrade pip kaggle six
ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle

systemctl enable --now docker jenkins
systemctl restart jenkins
echo
echo "Jenkins: http://$(curl -s ifconfig.me 2>/dev/null || echo '<vm-ip>'):8080"
echo "Initial admin password: $(cat /var/lib/jenkins/secrets/initialAdminPassword 2>/dev/null || echo 'see /var/lib/jenkins/secrets/initialAdminPassword')"
kaggle --version || true
