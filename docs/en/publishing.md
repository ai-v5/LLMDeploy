# Website publishing and search discovery

The [Chinese homepage](https://ai-v5.github.io/LLMDeploy/) and [English homepage](https://ai-v5.github.io/LLMDeploy/en/) are built from a shared public allowlist. Each entry in `site/config.json` pairs a Chinese source and the English source, title, and description. English routes follow the matching Chinese route under `/en/`.

## Build and publish

The build reads the listed Markdown, the two homepage templates, and the shared stylesheets and analytics assets. It publishes explicitly allowlisted Google verification files. The homepage contains the deployment and operations links. Document pages keep the home and language links and direct links to required assets. References to other site guides appear as plain text. Each language has its own canonical URL and links to its counterpart via `hreflang`. The sitemap includes both languages.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r site/requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/build_site.py --output local/site-preview
.venv/bin/python -m http.server 8080 --directory local/site-preview
```

On Windows, use `.venv/Scripts/python.exe`. Use a new output directory. Local builds retain production canonical and document URLs.

In repository Settings → Pages, set the source to **GitHub Actions**. The Pages workflow runs tests and builds the site on pull requests. A push to `main` or a manual run on `main` publishes the generated artifact. To add a deployment page, fill out the [new hardware template](new-platform.md), register its recipe, and add the bilingual entry.

## Google Search Console

The [existing HTML verification file](https://ai-v5.github.io/LLMDeploy/googlef1de4c0e8dff2f1b.html) is served at the project root and copied byte for byte. Keep its config entry after owner verification. An optional public HTML token can be configured as `google_site_verification`. Do not place account credentials there.

Submit the [sitemap](https://ai-v5.github.io/LLMDeploy/sitemap.xml) from the site's URL-prefix property after confirming ownership. Google determines crawling and indexing. See Google's [ownership verification instructions](https://support.google.com/webmasters/answer/9008080).
