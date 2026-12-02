# Deploying Franok 0.7.0

Franok ships to [the website](https://franok.yunusemrevurgun.com/), the [Hugging Face model repository](https://huggingface.co/yunusemrejr/Franok/tree/main/releases/v0.7.0), and [GitHub Releases](https://github.com/yunusemrejr/Franok/releases/tag/v0.7.0). The website and Ubuntu app share the `web/` bundle. Release metadata pins the weights to a Hugging Face commit and records the SHA-256 and byte length of each asset.

## Stage a release

Use the [0.7.0 release script](../deploy/release-0.7.sh) from the repository root. It defaults to dry-run mode. A dry run can still export weights, build a package and run checks in a temporary staging directory. Use `--help` for options and stage names.

1. Provide completed exports with `--export DIR` or a checkpoint directory with `--run DIR`. The `export` stage prepares Q4, Q8 and F32 weights and manifests. The `hf` stage publishes those files, the tokenizer and the licence under `releases/v0.7.0/`.
2. Supply measured throughput and its device, an evaluation summary and public HTTPS report URL, and the Plan hold threshold with `--hold NUMBER`. A reply is held for a helper when the model's top decision is one the app routes and its probability is at least this number. The `stage` step uses the uploaded Hugging Face commit SHA to fill a copy of [`web/release.json`](../web/release.json), writes `plan.hold`, and writes the three format manifests into staging. Give `--revision SHA` when resuming from an existing model upload. Do not deploy the checkout's placeholder metadata.
3. Run `preflight export hf stage deb` with `--publish` and the inputs above. The `stage` step also rejects a bundle with a missing import or a reference to a retired asset. The `deb` step builds the package, writes its byte length and SHA-256 into the release receipt, writes `SHA256SUMS`, and runs the release and desktop checks. Review the staged bundle and commit its exact `web/` tree on `main` before continuing.
4. Resume with `--publish --staging DIR installer site source github local`, using the staging directory printed by the first run. `installer` mirrors the package to Hugging Face and Namecheap. `site` deploys the committed bundle. `source` mirrors the committed source to Hugging Face. `github` pushes the annotated `v0.7.0` tag, which starts the [Ubuntu release workflow](../.github/workflows/ubuntu-release.yml). `local` installs and tests the source launcher.

Publish the [model card](MODEL_CARD.md) separately as the Hugging Face repository's root `README.md`. The `source` stage only updates the versioned source mirror.

### Plan and Sense assets

The website deploys the whole committed `web/` tree. The Ubuntu packager copies its input web bundle. The 0.7 bundle keeps the Sense API in `semantic.mjs`, the reply renderer and plan view in `reply.mjs` and `planview.mjs`, the helpers in `make.mjs`, `make.css` and `convert.mjs`, the logo in `franok.svg`, and the Archivo and Newsreader fonts under `fonts/`. `release.json.plan.hold` carries the hold threshold. Sense runs from the `sense.*` tensors in the weights file; there is no separate search index, search worker or `recall.bin`.

Before running the publish stages, check that staging preserves those files and `release.json.plan.hold`, and that the bundle contains no reference to the retired `recall.bin`, `search-worker.mjs` or `cup.svg`. The `stage` step checks the bundle's links and imports and rejects those retired names. The tokenizer file and its vocabulary must match the tensor manifests.

## Website

Configure `origin` for GitHub and `namecheap` for the dedicated bare repository on the cPanel host. Keep SSH authentication in the maintainer's SSH configuration. The proxied Cloudflare A record points to the Namecheap origin, which serves the site's own document root.

```sh
git remote add namecheap namecheap-git:/home/ACCOUNT/repositories/franok.yunusemrevurgun.com.git
```

Install [the post-receive hook](../deploy/post-receive) as the executable `hooks/post-receive` in the bare repository, or use `bash deploy/publish.sh --update-hook`. That command updates the hook, pushes clean `main` to `origin` and `namecheap`, and checks the public `revision.txt`. The site deploy is triggered by `git push namecheap main`.

The hook extracts the pushed `web/` tree into a staging directory, checks the required files, and publishes it under `/r/<rev>/`. It switches the site's homepage to that revision by writing a `<base>` URL. Existing releases and the downloads directory stay in place. The site installs [the Apache configuration](../deploy/htaccess) with each revision. To roll back the site, revert the release changes on `main` and publish the revert.

Cross-origin isolation lets the runtime use `SharedArrayBuffer` for up to four compute threads. Apache and Electron send both headers:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

The model fetches from Hugging Face use CORS. Keep both headers through Cloudflare; without isolation the runtime falls back to one thread. After deploying, check `revision.txt` against `git rev-parse HEAD`, then inspect the public page's response headers and confirm `crossOriginIsolated` is `true` in the browser. Load the model and send a follow-up in the same chat. Send `18 × 24 + 7` and confirm the calculator answers, then ask for a chart and confirm the helper draws it. On the site and in the packaged app, open Search and confirm that word matches appear by default. Enable **Search by meaning across English and Turkish** and use a query in one language to find a related turn in the other.

## Ubuntu

Install the `amd64` package from GitHub Releases with `sudo apt install ./franok_0.7.0_amd64.deb`. The package registers `franok.desktop`. The Electron app prefers Q8, verifies the weight file against the recorded SHA-256 and caches it in the user's application data for offline use.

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

The stable [Ubuntu download URL](https://franok.yunusemrevurgun.com/downloads/ubuntu) redirects to `/downloads/franok_0.7.0_amd64.deb`, then to the GitHub release asset. Add `?mirror=origin` to the versioned site URL to fetch the Namecheap copy. Verify that both copies match `SHA256SUMS` before announcing the release.

## Licence and attribution

Franok's code and trained weights are [MIT licensed](../LICENSE). The model is by Yunus Emre Vurgun. See the [data guide](data.md) for upstream dataset licences and attribution.

See the [0.7 evaluation](evaluation/v7/final.md) for export sizes, checksums and runtime measurements, and the [0.6 evaluation](evaluation/v6/final.md) for the measurement method.
