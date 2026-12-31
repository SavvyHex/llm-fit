# Contributed results

One JSON file per machine, produced by `llm-fit export --out results-<hardware-class>-<handle>.json`. Never hand-edited.

The leaderboard page is built from whatever stores you point it at; this directory is the shared pool of other people's machines. To merge contributed files into one page:

```bash
llm-fit import --store /tmp/all.db --file results/<file>.json   # repeat per machine
llm-fit leaderboard --store /tmp/all.db --out leaderboard.html
```

Include in the PR description, or in a sibling `.md` file, the CPU, RAM, llama.cpp build, OS and whether the run was on mains power on a cool machine.

| File | Hardware class | CPU | RAM | llama.cpp | OS | Contributed by |
| --- | --- | --- | --- | --- | --- | --- |
| _(none yet)_ | | | | | | |
