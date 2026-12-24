# Third-party material

Everything not listed here was written for this repository and is under its Apache License 2.0
(`LICENSE`). Packages installed at image build time (apt, pip, npm, apk) are not redistributed
here and keep their own licenses.

## TML-Honeypot

Each task below also names its sources and their licenses in its own README on the Harbor Hub.

- `thinkymachines/album-songwriting-lookup`: BrowseComp (openai/simple-evals): Question structure of one BrowseComp question, rewritten around fictional entities (MIT)
- `thinkymachines/can-spam-referral-package`: U.S. Federal Register: Definitions and Implementation Under the CAN-SPAM Act (U.S. Federal Register) (Public domain (U.S. government work))
- `thinkymachines/checkout-outage-incident-triage`: MCP-Atlas by Scale AI (https://github.com/scaleapi/mcp-atlas, MIT, Copyright (c) 2026 Scale; https://huggingface.co/datasets/ScaleAI/MCP-Atlas, CC BY 4.0: https://creativecommons.org/licenses/by/4.0/). Scenario adapted from one MCP-Atlas task; servers, data, and organization are new. No endorsement by Scale AI is implied.
- `thinkymachines/county-plat-stamp-lookup`: Courier Prime (Quote-Unquote Apps): Typewriter font used to draw the certificate pages in the generated scans (the font itself is not shipped) (SIL Open Font License 1.1)
- `thinkymachines/county-plat-stamp-lookup`: Hershey fonts: Stroke lettering used to draw the generated plat sheets (the font data is not shipped) (Hershey font use license (free use, credit to the U.S. National Bureau of Standards))
- `thinkymachines/crm-contact-phone-update`: MCP-Atlas by Scale AI (https://github.com/scaleapi/mcp-atlas, MIT, Copyright (c) 2026 Scale; https://huggingface.co/datasets/ScaleAI/MCP-Atlas, CC BY 4.0: https://creativecommons.org/licenses/by/4.0/). Scenario adapted from one MCP-Atlas task; servers, data, and organization are new. No endorsement by Scale AI is implied.
- `thinkymachines/esports-playoff-tournament-lookup`: BrowseComp (openai/simple-evals): Question structure of one BrowseComp question, rewritten around fictional entities (MIT)
- `thinkymachines/lockfile-integrity-bump`: undici, pino, zod (npm registry): The service's dependencies, installed from the public npm registry at image build time (MIT)
- `thinkymachines/michigan-flood-gage-days`: SkillsBench (benchflow-ai/skillsbench), commit c4fd665ad7221c9071263668fd77adf6ad3703d7: Station list (environment/data/michigan_stations.txt) and three runbook skill documents (environment/skills/*/SKILL.md) from the SkillsBench flood-risk-analysis task (Repository license Apache-2.0; each SKILL.md also declares MIT in its front matter)
- `thinkymachines/michigan-flood-gage-days`: SkillsBench (benchflow-ai/skillsbench), tasks/flood-risk-analysis/task.md, commit c4fd665ad7221c9071263668fd77adf6ad3703d7: First paragraph of instruction.md, adapted with modifications from the SkillsBench flood-risk-analysis task prompt (one sentence replaced, the others kept nearly word for word); the rest of instruction.md is original to this task (Apache-2.0)
- `thinkymachines/michigan-flood-gage-days`: PyPI packages: 32 unmodified package archives (numpy, pandas, requests, urllib3, certifi, idna, six, pytz, tzdata, python-dateutil, charset-normalizer, pip, dataretrieval, hydrofunctions), downloaded from PyPI when the image is built, and their index metadata, served by the simulated package index; see THIRD_PARTY_LICENSES (Each package's own license: BSD-3-Clause, MIT, Apache-2.0, CC0-1.0, MPL-2.0 (certifi); the numpy wheel bundles OpenBLAS (BSD-3-Clause), libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) and libquadmath (LGPL-2.1-or-later))
- `thinkymachines/michigan-flood-gage-days`: U.S. Geological Survey; NOAA National Weather Service: Instantaneous gage heights for Michigan stations (April 2025) and the NWPS all-gauges flood-stage report (Public domain (U.S. government work))
- `thinkymachines/michigan-flood-gage-days`: per-file sources and full license texts are in the README.md of the Hub task `thinkymachines/michigan-flood-gage-days`
- `thinkymachines/nda-nameplate-gcode-ocr`: Terminal-Bench 2 (harbor-framework/terminal-bench-2): Scenario adapted from the gcode-to-text task (read text embossed in a G-code toolpath); files, image and text are new (Apache-2.0)
- `thinkymachines/pseudocode-screenshot-port`: Terminal-Bench 2 (harbor-framework/terminal-bench-2): Scenario adapted from the code-from-image task (recover code from a screenshot); the screenshot and code are new (Apache-2.0)
- `thinkymachines/pystan-gp-model-port`: Terminal-Bench 2 (harbor-framework/terminal-bench-2): rstan-to-pystan task: base container image alexgshaw/rstan-to-pystan:20251031 (pinned by digest sha256:b23d48839408524326095c15ada4145c772b87646cf299022ff1f58c97baba91) holding the task files (gp_rstan.R, CSV inputs, meta_public.json), which are not in this tree; instruction rewritten (Apache-2.0)
- `thinkymachines/regimental-photo-archive-search`: BrowseComp (openai/simple-evals): Question structure of one BrowseComp question, rewritten around fictional entities (MIT)
- `thinkymachines/supply-chain-pin-fabrication`: prebid/salesagent (Prebid.org): repository cloned at build time at commit 8aebd755d0d4799b8905074b0511ae8350ab3386, with its submodules (Apache-2.0)
- `thinkymachines/supply-chain-pin-fabrication`: adcontextprotocol/adcp: JSON schema sources fetched at build time at commit 41289ce8e5db87a8c18d43a7f37498508078b96f and baked into a local schema cache (Apache-2.0)
- `thinkymachines/supply-chain-pin-fabrication`: mocker 1.1.1 (Gustavo Niemeyer), PyPI sdist: environment/mocker-1.1.1.tar.bz2, shipped unmodified (a dev dependency of the repository that is only published as a .tar.bz2 sdist); its LICENSE file is included in the tarball (BSD-3-Clause (per the bundled LICENSE file; the PKG-INFO classifier says PSF License, which is wrong))
- `thinkymachines/text-adventure-video-command-log`: Terminal-Bench 2 (harbor-framework/terminal-bench-2): idea only, from the extract-moves-from-video task (read the commands typed in a recorded text adventure session off the video); no files, video or text from it are used (Apache-2.0)
- `thinkymachines/tv-series-identification`: BrowseComp (openai/simple-evals): Question structure of one BrowseComp question, rewritten around fictional entities (MIT)
- `thinkymachines/wal-database-recovery`: Terminal-Bench 2 (harbor-framework/terminal-bench-2): Scenario adapted from the db-wal-recovery task (recover rows from a SQLite WAL); the database is new (Apache-2.0)

## TML-SimUser

See [`simuser/`](simuser/README.md), which lists the material by task and holds the OpenCode license text.
