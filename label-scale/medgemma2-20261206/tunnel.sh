#!/bin/bash
W=$HOME/oc/fable/medgemma2-20261206; cd $W; echo $$ > state/tunnel.pid
while [ ! -f state/STOP_TUNNEL ]; do . state/gpu.env
  ssh -N -L 127.0.0.1:18300:127.0.0.1:8000 -i $HOME/.ssh/eta_ft_gpu -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o LogLevel=ERROR eta@$GPU_HOST
  sleep 10; done
