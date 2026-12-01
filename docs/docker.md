# Run the classifier with Docker

The project uses two containers:

- **app**: Python and the project code. It runs one command (eval, report or gate) and then stops.
- **ollama**: the model server. It has no project code.

| File | Purpose |
|---|---|
| `Dockerfile` | Builds the app image. uv installs the packages from `uv.lock` (without pytest). The `test` stage adds the dev group and runs the unit tests. |
| `.dockerignore` | Keeps `.venv/`, caches, results and reports out of the image. |
| `compose.yaml` | Starts Ollama, downloads the models and runs the app. |

## 1. Build

```powershell
docker compose build app                                   # runtime image (about 220 MB)
docker build --target test -t email-classifier:test .      # optional: run the 39 unit tests in the image
```

## 2. Choose the Ollama server

### Option A: the Ollama on your computer (recommended on this laptop)

You already have the models. The app connects to your computer through `host.docker.internal`.

```powershell
docker compose run --rm --no-deps -e OLLAMA_HOST=http://host.docker.internal:11434 app email_classifier.evaluate --concurrency 4
```

`--no-deps` stops Compose from starting the Ollama container.

### Option B: the full stack (other computers, servers)

The first run downloads `llama3.1:8b` (about 5 GB) into the `ollama-models` volume. Later runs use
the volume.

```powershell
docker compose run --rm app email_classifier.evaluate --concurrency 4
```

## 3. Commands

The image runs `python -m <module>`. Put the module name first, then its options.

| Task | Command (add the Option A flags if you use the host Ollama) |
|---|---|
| Eval | `docker compose run --rm app email_classifier.evaluate --concurrency 4` |
| Eval of one prompt | `docker compose run --rm app email_classifier.evaluate --prompt-version v2` |
| HTML report | `docker compose run --rm app email_classifier.report` |
| Report, no question | `docker compose run --rm app email_classifier.report --yes` |

The report asks you to confirm the baseline. `docker compose run` gives the container a terminal,
so you can answer. `--open` does not work in a container: open the file in `evals\reports\` yourself.

## 4. Where the files go

These folders are bind mounts. The files stay on your computer:

- `evals/results/`: the run results. The drift history continues across runs.
- `evals/reports/`: the HTML reports.
- `evals/baseline.yaml`: the pinned baseline.
- `prompts/` (read-only): the container uses the prompts on your disk, so you can test a new
  prompt without a new build. Remove that line in `compose.yaml` to use the prompts in the image.

## 5. Stop and clean up

```powershell
docker compose down                 # stops Ollama; the models stay in the volume
docker compose down --volumes       # also deletes the downloaded models (about 5 GB)
```

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `Connection refused` with Option A | Ollama is not running on your computer. Start it, then try again. |
| Ollama stops with "out of memory" (Option B) | The Docker virtual machine has too little memory. `llama3.1:8b` needs about 6 GB. Raise `memory=` in `%UserProfile%\.wslconfig` (for example `memory=10GB`), then run `wsl --shutdown`. |
| The wrong prompt version runs | The container uses `prompts/` from your current git branch. Check the branch with `git branch --show-current`. |
| `Permission denied` on `evals/results` (Linux hosts) | Your user ID is not 1000. Build with `docker compose build --build-arg APP_UID=$(id -u) app`. |
