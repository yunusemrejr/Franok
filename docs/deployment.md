# Deploying Franok 2.0.0

Franok ships two models — **Franok V2** (`v2`, default general EN+TR) and **Franok V2 Logic** (`v2-logic`, math, logic, code, trivia and level control) — to [the website](https://franok.yunusemrevurgun.com/), the [Hugging Face model repository](https://huggingface.co/yunusemrejr/Franok/tree/main/releases/v2.0.0), and [GitHub Releases](https://github.com/yunusemrejr/Franok/releases/tag/v2.0.0). The website and Ubuntu app share the `web/` bundle. Release metadata pins both models' weights to a Hugging Face commit and records the SHA-256 and byte length of every asset.

## Stage a release

Use the [2.0.0 release script](../deploy/release-2.0.sh) from the repository root. It defaults to dry-run mode. A dry run can still export weights, build a package and run checks in a temporary staging directory. Use `--help` for options and stage names.

1. Provide completed exports with `--export-v2 DIR --export-logic DIR` or checkpoints with `--run-v2 DIR --run-logic DIR`. The `export` stage prepares `franok-echo-v4` Q4 (~37.7 MB), Q8 (~57.7 MB) and F16 (~98.4 MB) weights and manifests for each model, checking every file stays strictly under 100 MB. The `hf` stage publishes `v2/` and `v2-logic/` weights, tokenizer and licence under `releases/v2.0.0/`.
2. Supply measured throughput and its device, an evaluation summary and public HTTPS report URL, and the Helm Plan hold threshold with `--hold NUMBER` (default `0.45`). A reply is held for a helper when the model's top decision is one the app routes and its probability is at least this number. The `stage` step uses the uploaded Hugging Face commit SHA (persisted to `$staging/revision`, or passed with `--revision SHA` when resuming) to write [`web/release.json`](../web/release.json) (`defaultModel: "v2"`, `default: "q4"`, `models.v2`, `models["v2-logic"]`, `plan.hold`) and stage `web/v2/` and `web/v2-logic/` manifests. Do not deploy placeholder metadata.
3. Run `preflight export hf stage deb` with `--publish` and the inputs above. The `stage` step validates all imports, manifests and tokenizer contiguity and rejects retired assets. The `deb` step builds `franok_2.0.0_amd64.deb`, writes its byte length and SHA-256 into `web/installer.json` and `SHA256SUMS`, and runs the release and desktop checks. Review the staged bundle and commit its exact `web/` tree on `main` before continuing.
4. Resume with `--publish --staging DIR installer site source github local`, using the staging directory printed by the first run. `installer` mirrors the package to Hugging Face and Namecheap. `site` deploys the committed bundle. `source` mirrors the committed source to Hugging Face. `github` pushes the annotated `v2.0.0` tag, which starts the [Ubuntu release workflow](../.github/workflows/ubuntu-release.yml). `local` installs and tests the source launcher.

Publish the [model card](MODEL_CARD.md) separately as the Hugging Face repository's root `README.md`. The `source` stage only updates the versioned source mirror.

### Helm Plan and Sense assets

The website deploys the whole committed `web/` tree. The Ubuntu packager copies its input web bundle. The 2.0 bundle carries the `franok-echo-v4` WASM runtime (`franok*.wasm`, `engine.mjs`), dual-model manifests under `web/v2/` and `web/v2-logic/`, the Sense API in `semantic.mjs`, the reply renderer and 8-head Helm Plan view in `reply.mjs` and `planview.mjs`, the helpers in `make.mjs`, `make.css` and `convert.mjs`, the logo in `franok.svg`, and the Archivo and Newsreader fonts under `fonts/`. `release.json.plan.hold` carries the hold threshold. Sense runs from the `sense.*` tensors inside each model's weights file.

Before running the publish stages, check that staging preserves both `v2/` and `v2-logic/` manifests and `release.json.plan.hold`, and contains no reference to retired `recall.bin`, `search-worker.mjs` or `cup.svg`. The tokenizer vocabulary must match the tensor manifests of both models.

## Website

Configure `origin` for GitHub and `namecheap` for the dedicated bare repository on the cPanel host. Keep SSH authentication in the maintainer's SSH configuration. The proxied Cloudflare A record points to the Namecheap origin, which serves the site's own document root.

```sh
git remote add namecheap namecheap-git:/home/ACCOUNT/repositories/franok.yunusemrevurgun.com.git
```

Install [the post-receive hook](../deploy/post-receive) as the executable `hooks/post-receive` in the bare repository, or use `bash deploy/publish.sh --update-hook`. That command updates the hook, pushes clean `main` to `origin` and `namecheap`, and checks the public `revision.txt`. The site deploy is triggered by `git push namecheap main`.

The hook extracts the pushed `web/` tree into a staging directory, checks the required `v2/` and `v2-logic/` manifests (with backwards-compatible fallback for single-model layouts), and publishes it under `/r/<rev>/`. It switches the site's homepage to that revision by writing a `<base>` URL. Existing releases and the downloads directory stay in place. The site installs [the Apache configuration](../deploy/htaccess) with each revision. To roll back the site, revert the release changes on `main` and publish the revert.

Cross-origin isolation lets the runtime use `SharedArrayBuffer` for up to four compute threads. Apache and Electron send both headers:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

The model fetches from Hugging Face use CORS. Keep both headers through Cloudflare; without isolation the runtime falls back to one thread. After deploying, check `revision.txt` against `git rev-parse HEAD`, then inspect the public page's response headers and confirm `crossOriginIsolated` is `true` in the browser. Verify Franok V2 loads Q4 by default (Q8 optional on web; no F16 on web), switch to Franok V2 Logic, inspect the 8-head Helm Plan view, test `18 × 24 + 7` and a chart request, and verify cross-lingual EN/TR Sense search.

## Ubuntu

Install the `amd64` package from GitHub Releases with `sudo apt install ./franok_2.0.0_amd64.deb`. The package registers `franok.desktop`. The Electron app loads **Franok V2** in **Q4** by default, lets the user switch between **Franok V2** and **Franok V2 Logic** and choose **Q4**, **Q8** or **F16**, verifies each weight file against its recorded SHA-256, and caches weights content-addressed by SHA-256 in the user's application data for offline use.

For a source installation from the checkout:

```sh
npm ci
npx install-electron
npm run install:ubuntu -- --pin
gtk-launch franok
```

Omit `--pin` to register the launcher without adding a dock favorite. If the checkout moves, quit the app and run the installer again. The renderer uses sandboxing and context isolation. The source launcher can reuse an installed root-owned Chromium sandbox helper; the `.deb` includes its own.

## Ubuntu release and download mirrors

The release script invokes [the desktop packager](../desktop/package.py) with the staged `web/` bundle. The package version comes from `release.json`. The workflow checks the Debian version, byte length and SHA-256 against the tagged receipts and publishes the package with `SHA256SUMS`. The [installer mirror script](../deploy/publish-installer.sh) verifies the Namecheap copy against the same receipt.

The stable [Ubuntu download URL](https://franok.yunusemrevurgun.com/downloads/ubuntu) redirects to `/downloads/franok_2.0.0_amd64.deb`, then to the GitHub release asset. Add `?mirror=origin` to the versioned site URL to fetch the Namecheap copy. Verify that both copies match `SHA256SUMS` before announcing the release.

## Licence and attribution

Franok's code and trained weights are [MIT licensed](../LICENSE). The model is by Yunus Emre Vurgun. See the [data guide](data.md) for upstream dataset licences and attribution.

See the [2.0.0 release notes](releases/2.0.0.md) and [model card](MODEL_CARD.md) for export sizes, checksums, Helm control results and `eval/v2/` measurements.
