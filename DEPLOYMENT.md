# Deploying Relay

The service is a single-instance demonstration for synthetic messages. It uses SQLite and a shared reviewer account. Keep it private. Use a real identity provider, access controls, a retention policy, rate limiting, encryption and an independent privacy/security review before considering customer data.

## Free browser demo

GitHub Pages serves the checked-in docs directory from main. No server secrets or database are included. Preview the exact static files with `python3 -m http.server 8790 --bind 127.0.0.1 --directory docs`. After changes to the shared UI, run `python build_pages.py` and commit the updated docs files.

To update the public model after training and calibration, install requirements-web.txt, run `RELAY_DEVICE=cpu python export_web.py`, then `python web_audit.py` and `python build_pages.py`. Check the new measurements before publishing. ONNX Runtime Web 1.31.1 files are vendored alongside the browser model. See [third-party notices](docs/NOTICE.txt).

## Local service

From a prepared checkout run `make run`, then open [Relay](http://127.0.0.1:8787). Without a password, the app accepts loopback traffic only. Stop the server before binding another service to the same port.

## Local container

Install Docker Engine with Compose v2. Run `make install` and `make all` first if you do not have the checkpoints. The build includes the selected MiniLM checkpoint, its policy and the evaluation report. It excludes the local queue, environment file, raw downloads, MLflow store and baseline weights.

```bash
export RELAY_PASSWORD="$(openssl rand -hex 24)"
docker compose up --build --wait
curl -fsS -u "reviewer:$RELAY_PASSWORD" http://127.0.0.1:8787/api/overview
docker compose logs --tail 40 relay
docker compose down
```

Use username `reviewer` and the value of RELAY_PASSWORD. A named volume keeps the queue across container replacements. The app runs as UID 10001 and loads the encoder offline. The health endpoint only reports readiness. A checkpoint fingerprint mismatch stops startup. Rebuild the policy with the exact weights and tokenizer used for deployment.

## Cloud VM and GitHub Actions

The deployment job targets an existing Linux x86-64 VM with Docker and Compose v2. It uses a Caddy reverse proxy with HTTPS. No paid resources are created by the workflow.

1. Point a domain at the VM. Permit inbound HTTP and HTTPS for Caddy. Limit SSH to trusted access. Use a dedicated deploy account. Docker access is highly privileged.
2. On the VM create a private `~/relay/.env` file with mode 600. Set `RELAY_DOMAIN` to the hostname without a scheme and `RELAY_PASSWORD` to a long random ASCII password. Keep both outside Git.
3. In GitHub configure a protected `production` environment. Add `RELAY_VM` (user@hostname), `RELAY_SSH_KEY` (dedicated ED25519 private key), and `RELAY_KNOWN_HOSTS` (host key verified independently). Limit deployment to trusted main-branch changes. Use an environment approval gate where available.
4. Run **Train, verify and deploy Relay** from the main branch with **deploy** enabled. Pull requests and ordinary pushes to main run verification only. The job retrains both models, evaluates them, checks the quality gates, builds the image and tests the authenticated API before exporting that same image for deployment.
5. Check the HTTPS health endpoint and sign in as reviewer. Route one synthetic card query and one unrelated query. Resolve the second and verify that its text is gone from the resolved view. Check the queue after a restart.

On deployment failure the script attempts to restore the previous recorded image. For manual rollback run `bash deploy.sh relay:PREVIOUS_COMMIT_SHA` from the VM's relay directory with a previously loaded image. Rollback does not revert the database. Back up the queue before schema changes. The current deployment requires one replica and a persistent volume. No zero-downtime guarantee is made.

The workflow expects outbound access to Hugging Face, GitHub, PyPI, the PyTorch CPU index and container registries. The local machine used for development had no Docker daemon or linked deployment target. Validate the workflow on your runner before claiming a live deployment.

See [Docker Compose interpolation](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/), [GitHub deployment environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/control-deployments), and [Caddy reverse proxy](https://caddyserver.com/docs/quick-starts/reverse-proxy/).
