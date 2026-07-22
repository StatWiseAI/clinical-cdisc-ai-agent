# Deploy on Ubuntu Server

## 1. Install Docker
```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo \"$VERSION_CODENAME\") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

## 2. Copy project to server
Use Git, SCP, or SFTP.

## 3. Configure environment
```bash
cp .env.example .env
nano .env
```

## 4. Start service
```bash
sudo docker compose up --build -d
```

## 5. Open firewall if needed
```bash
sudo ufw allow 8501/tcp
```

## 6. Check logs
```bash
sudo docker compose logs -f
```
