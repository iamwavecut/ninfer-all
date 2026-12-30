# NInfer-all download catalog

Edit [models.json](models.json) in this repository. It defines public downloads and their relationships.
The server discovers installed models from local files and presets. It does not need network access.

## Publish a change

1. Add the artifact to `artifacts` with a stable ID. Keep that ID when you replace the file.
2. Use `main` for WaveCut repositories. They can discard older commits. Pin other repositories to a full commit.
3. Record the commit you inspected in `verified_commit`. Copy the size and LFS SHA-256 from the same Hub response.
4. For a new model, append its ID, first publication date and family to `published`. Order breaks ties.
5. Update the relationships. Run the following commands at the project root and review the diff before you merge.

```sh
python3.11 scripts/catalog.py export
python3.11 scripts/catalog.py check --remote
```

The export supplies the ten fields that the Windows and Linux launchers, Docker packages and diagrams use.
The CLI accepts native artifacts. The JSON catalog also includes GGUF LoRAs.
Keep the measured memory recommendations in `scripts/chat-models.txt` keyed by model ID.

Use `python3.11 scripts/catalog.py diff` to compare against Hub main without writing files.
This includes repositories pinned to an earlier commit. The remote check uses the published pin.
To advance one external pin, review the diff and run `python3.11 scripts/catalog.py refresh ID --latest`.
Use `python3.11 scripts/catalog.py refresh ID` to accept one file's size, SHA-256 and commit locally.
Review changes before publication. A new commit with identical file bytes does not require a new download.
The remote check fails for changed bytes or missing files. Release tests check the export and references offline.

## Relationships

A model can name one default table in `needs`. The `tables` map lists replacements by default table ID.
An adapter names its default base model in `needs`. The `links` map lists additional compatible models
for adapters and all compatible models for drafters and LoRAs. A drafter link includes its `spec` mode.
The inference engine checks the actual operands when it loads the files.

## Desktop metadata API

See the JSON Schemas for the [index](updates.schema.json), [release](release.schema.json)
and [catalog](models.schema.json). The exporter also checks the relationships between records.

Read `https://ninfer-all.selit.ski/v1/updates.json` with GET. Keep the ETag for conditional requests.
A 304 retains the cached index. A manual refresh requests the index and catalog unconditionally.
Verify each manifest against the SHA-256 in its path before you replace the local copy.
Keep the last verified copy on failure. The built-in catalog supports first use offline.

The index has integer `schema` 1 and three independent entries.

| Entry | Fields |
| --- | --- |
| `catalog` | `sha256` and `manifest` at `/v1/catalog/<sha256>.json`. The bytes match this repository's models.json. |
| `server` | `version` and `manifest` at `/v1/releases/<sha256>.json` for the latest stable server release |
| `desktop` | Same fields as server, or null until the first stable Desktop release |

The release manifest has integer `schema` 1, `tag_name`, `html_url` and an `assets` array.
Each asset has `name`, integer byte `size`, `digest` as `sha256:<hex>` and `browser_download_url`.
Download from the original project and verify each file. Do not send installed model IDs to the service.

Server tags use YYYY-MM-DD.N. Desktop tags use desktop-YYYY-MM-DD.N and do not move GitHub's latest release.
The index accepts a Desktop release with a Windows ZIP, a Linux tar.gz and `SHA256SUMS.txt`.
The publisher includes the SHA-256 digest of each package and each detached signature in this file.
The index omits the Desktop prefix from `version`. Compare the date and numeric suffix within each channel.
A catalog change alone does not require a Desktop build.
