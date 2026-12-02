# Dhub releases

| Public identity | Compatibility identifiers |
| --- | --- |
| Product and MCP display title `Dhub` | MCP protocol server ID `datahub-cli`, configuration key `datahub`, and `datahub_*` tool names |
| Primary command `dhub` | Legacy commands `datahub` and `datahub-cli`, module `datahub` |
| GitHub `tyler-ungerman/dhub` | PyPI project `datahub-cli` and its release history |
| Dhub documentation and visuals | Existing config paths, environment variables, SQLite schemas, and on-disk markers |

## Trusted Publishing

In [PyPI publishing settings](https://pypi.org/manage/project/datahub-cli/settings/publishing/), configure the GitHub publisher for the existing project using these values.

| Field | Value |
| --- | --- |
| Owner | `tyler-ungerman` |
| Repository name | `dhub` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

A GitHub repository rename changes the identity PyPI checks, including when GitHub redirects the old URL. [PyPI Trusted Publishing troubleshooting](https://docs.pypi.org/trusted-publishers/troubleshooting/).

Build and test the release commit, verify CI has passed, and run the [Publish to PyPI workflow](https://github.com/tyler-ungerman/dhub/actions/workflows/publish.yml) manually to check publishing authorization without uploading. After the check passes, publish a GitHub Release from that commit with the corresponding version tag. The `Publish to PyPI` workflow builds and tests both artifacts before publishing. Verify the result by running `uvx --from datahub-cli==0.4.0 dhub --version`.

If the release event fails to start the workflow, run **Publish to PyPI** manually on `main` and enter the published tag in `release_tag`. Leaving it blank runs the authorization check.

## Visual assets

The walkthrough and screenshots live in `docs/assets/`. The GitHub social card is `docs/assets/social-preview.png`. Upload it in the repository’s **Settings → Social preview**. Use application captures from a demo catalog when updating the walkthrough.
