# Eval viewer

Local web page for UniVTAC evaluation results:
- the episode video and the debug curves (tactile prediction error, gripper, task state), synced by a step slider;
- a 3D view of the gripper path, the arm and the objects.

Nothing is precomputed. New evaluations show up when the page is reloaded.

## Start (on thasos)

The server runs in the background on port 8080 and survives logout. It logs to `eval_result/eval_viewer.log`.

```bash
cd ~/proj/UniVTAC
setsid nohup ~/proj/cosmos3-wam/.venv/bin/python scripts/eval_viewer/server.py --port 8080 \
    > eval_result/eval_viewer.log 2>&1 < /dev/null &
```

It is not a system service, so it has to be started again after a reboot.

## Check / stop

```bash
pgrep -af "eval_viewer/server.py"          # running? (PID and command)
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/   # 200 when up
kill <PID>                                 # stop, PID from pgrep
```

## Open

- On thasos: http://127.0.0.1:8080
- From the Mac (VPN needed for ssh): forward the port, then open http://127.0.0.1:8080
  ```bash
  ssh -L 8080:127.0.0.1:8080 thasos
  ```

Links can point at one view: `#run=<run path>&ep=<seed>_<result>&step=N&ov=<all:|seed:><run path>`.

## Options

`--port` (default 8765), `--host` (default 127.0.0.1), `--root` (default `eval_result`). Any Python with numpy can
run it.
