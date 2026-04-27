
도커 실행 명령어
docker run -d \
  --name DDAI \
  --network=host \
  --gpus '"device=0,1,2,3"' \
  --shm-size=10g \
  -v /NHNHOME/WORKSPACE/0526040015_A/DDAI/LNS:/NHNHOME/WORKSPACE/0526040015_A/DDAI/LNS \
  -w /NHNHOME/WORKSPACE/0526040015_A/DDAI/LNS \
  lns-verl:nonroot sleep infinity
