These three entries are mounted read-only into OpenCode's config directory (see job.yaml).

At start OpenCode 1.19.6 installs the npm package `@opencode-ai/plugin` into its config directory in the
background. The package is the SDK that user-written plugins and custom tools import; the kit has neither,
so nothing loads it. Offline the install can only fail, after a registry lookup the container cannot make.
OpenCode skips the install when the directory already has `node_modules` and a `package.json` and
`package-lock.json` that list the package, which is what these files say. `node_modules` is empty on purpose.
