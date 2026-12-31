# llm-fit

**What can this machine actually run?**

`llm-fit` benchmarks local LLMs on the machine in front of you, through llama.cpp, and tells you the largest model that fits in memory at a speed you would actually use. It stores every run, and turns the store into a static leaderboard page grouped by hardware class, so an 8GB laptop, a 16GB laptop and a Raspberry Pi 5 can be compared on measured numbers instead of guesses.

![llm-fit leaderboard at desktop width](docs/leaderboard-desktop.png)

> The page above is generated from `examples/dry-run`, which is **synthetic** data produced by `--dry-run`. No real benchmark numbers ship with this repository yet; see [What has actually been run](#what-has-actually-been-run).

## The problem

Every "can my laptop run a 7B model" answer online is either a spec-sheet guess ("4-bit 7B needs about 4.5GB, so yes") or a number from someone else's machine with no settings attached. Neither tells you whether the thing will produce tokens faster than you can read them, which is the part that decides whether you keep using it. RAM size tells you if a model loads. Only a timed generation tells you if it is usable. `llm-fit` measures the second thing, on your hardware, and keeps the receipts.

## Install

```bash
git clone https://github.com/SavvyHex/llm-fit
cd llm-fit
python -m pip install .
```

No runtime dependencies: standard library only. Python 3.9 or newer (developed and tested on 3.10).

You also need llama.cpp binaries on `PATH`, or pointed at explicitly:

```bash
# macOS
brew install llama.cpp

# Arch / Manjaro
sudo pacman -S llama.cpp

# or build from source: https://github.com/ggml-org/llama.cpp
export LLM_FIT_LLAMA_BENCH=/path/to/llama.cpp/build/bin/llama-bench
```

`llama-bench` is preferred. If only `llama-server` is present, `llm-fit` falls back to starting the server and timing one `/completion` request instead.

## Quickstart

```bash
# 1. What does llm-fit think this machine is?
llm-fit detect

# 2. Benchmark one or more GGUF files at 2048 and 4096 token context
llm-fit bench ~/models/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
              ~/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf

# 3. The answer
llm-fit fit

# 4. The page
llm-fit leaderboard --out leaderboard.html
```

`llm-fit fit` prints the summary directly:

```
machine        : laptop-16gb
cpu            : AMD Ryzen 7 7840U (8 cores)
memory         : 15.5 GB
usable bar     : 5 tok/s generation
runs on record : 8

Largest model at a usable speed: Llama-3.1-8B-Instruct Q4_K_M
  7.2 tok/s generation, 82.2 tok/s prompt processing, 2,048 token context, 5.82 GB peak RAM
```

(Those numbers are from the synthetic dry run. Yours will be whatever your machine does.)

To exercise the whole pipeline without llama.cpp or any model files:

```bash
llm-fit bench --dry-run
llm-fit leaderboard --out leaderboard.html
```

`--dry-run` writes rows marked synthetic through the same store and rendering code as a real run, and the page carries a banner saying so.

## What is measured

One row per run. A run is one model, one quantisation, one context length, on one machine.

| Field | Where it comes from |
| --- | --- |
| `pp_tok_s` | Prompt processing, tokens/second. `llama-bench -p 512`, or `timings.prompt_per_second` from `llama-server`. |
| `tg_tok_s` | Token generation, tokens/second. `llama-bench -n 128`, or `timings.predicted_per_second` from `llama-server`. |
| `ram_peak_gb` | The llama.cpp process's `VmHWM` from `/proc/<pid>/status`, sampled every 200 ms for the life of the run. |
| `wall_time_s` | Wall clock for the whole invocation, including model load. |
| `context_len` | The `-c` value the run was made with. |
| `hardware_class` | Derived: machine kind (laptop / desktop / sbc / server) plus RAM rounded up to a bucket, e.g. `laptop-16gb`, `raspberry-pi-5-8gb`. |
| `tool`, `tool_version` | Which binary, and its build commit where llama.cpp reports one. |

Settings, and why:

- **`-p 512 -n 128`.** 512 tokens of prompt and 128 generated tokens: long enough for the timings to settle, short enough that a 20-model sweep finishes over lunch.
- **`-r 3`.** llama-bench averages three repetitions per measurement. Raise `--repeats` for a quieter number.
- **Threads default to physical core count.** Hyperthreads usually cost throughput on memory-bound inference. Override with `--threads`.
- **Context lengths 2048 and 4096.** Context length changes both the KV cache footprint and throughput, so both are measured and the leaderboard shows the context the row's fastest result was recorded at.
- **CPU only.** llama.cpp runs with whatever GPU offload it defaults to (none, since `-ngl` is not passed). A detected GPU is recorded for context, but GPU offload is not benchmarked yet; see [Limitations](#limitations).

### The usable-speed bar

`llm-fit fit` reports the largest model whose measured generation speed clears a threshold, 5 tok/s by default:

- about 5 tok/s is roughly human reading speed, so the output arrives as fast as you can read it;
- 8 to 10 tok/s is where interaction stops feeling like waiting;
- below about 3 tok/s a chat turn takes minutes and you stop using the model.

Change it with `--min-tg`, and the leaderboard labels every row `usable` or `too slow` against the same number. The bar is a judgement, not a measurement, which is why it is a flag and not a constant buried in the code.

## Commands

| Command | What it does |
| --- | --- |
| `llm-fit detect [--json]` | Print detected hardware, the derived hardware class and whether a llama.cpp binary was found. |
| `llm-fit bench MODEL... [options]` | Benchmark GGUF files and store the results. `--context 2048,4096`, `--threads N`, `--repeats N`, `--backend auto\|llama-bench\|llama-server`, `--params-b`, `--quant`, `--store PATH`, `--dry-run`, `--timeout S`. |
| `llm-fit fit [--min-tg N] [--dry-run]` | The headline answer for this machine, from the store. |
| `llm-fit leaderboard [--out FILE] [--min-tg N] [--title T]` | Render the static HTML page. |
| `llm-fit export --out FILE` / `llm-fit import --file FILE` | Move results between machines as JSON. |
| `llm-fit demo --out DIR` | Regenerate `examples/dry-run`. |

Results live in `.llm-fit/results.db` (SQLite) unless `--store` says otherwise. The schema is one `runs` table; query it directly:

```bash
sqlite3 .llm-fit/results.db \
  "SELECT model_name, quant, context_len, tg_tok_s FROM runs
   WHERE hardware_class='laptop-16gb' ORDER BY tg_tok_s DESC LIMIT 10;"
```

Parameter count and quantisation are inferred from the filename (`Llama-3.1-8B-Instruct-Q4_K_M.gguf` gives 8.03B and `Q4_K_M`). Filenames lie, so `--params-b` and `--quant` override both.

## The leaderboard

One section per hardware class, one row per model and quantisation at the context length where it ran fastest, sorted so the biggest usable model is first. The page is a single HTML file with inline CSS, no JavaScript and no external requests, so it can be dropped on any static host, opened from disk, or emailed. It reflows into stacked cards on a phone.

![llm-fit leaderboard at phone width](docs/leaderboard-phone.png)

## Contribute a result for your machine

The leaderboard is only worth anything with more than one machine in it.

```bash
python -m pip install .           # or: pip install -e . for development
llm-fit detect                    # check the hardware class looks right
llm-fit bench ~/models/<your-model>.gguf --repeats 5
llm-fit export --out results-$(hostname).json
```

Then open a PR adding `results/<hardware-class>-<your-handle>.json` plus a line in `results/README.md` with your CPU, RAM, llama.cpp version and OS. Rules:

- One JSON file per machine, produced by `llm-fit export`, not hand-edited.
- Record the llama.cpp build you used. Results from different builds are not comparable and the file must say which one it is.
- Run on mains power, on a cool machine, with nothing else heavy running. Say so if you could not.
- Do not delete slower rows. A model that runs badly on your hardware is the useful data point.

## Layout

```
llm_fit/
  hardware.py    detect CPU, RAM, GPU, board; derive the hardware class
  models.py      parameter count and quantisation from a filename
  bench.py       drive llama-bench or llama-server; sample peak RAM
  store.py       SQLite schema, insert, query, JSON export/import
  leaderboard.py aggregate runs and render the static HTML page
  dryrun.py      synthetic runs for --dry-run
  cli.py         the command line
tests/           unittest suite, no model or llama.cpp needed
examples/dry-run/  synthetic results and the page they produce
docs/            screenshots used in this README
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

82 tests, no model and no llama.cpp required. They cover hardware parsing against captured `/proc` text, the store's schema and round trips, leaderboard aggregation and rendering, GGUF filename inference, `llama-bench` output parsing, the RAM sampler, and the CLI end to end on the dry-run path.

## What has actually been run

Stated plainly, because a portfolio piece that overstates itself is worse than a small one:

- **Verified:** the 82 unit tests pass on Python 3.10; `pip install .` and `pip install -e .` both work in a clean virtualenv; `llm-fit detect`, `bench --dry-run`, `fit`, `leaderboard`, `export`, `import` and `demo` were all run end to end; the rendered page was inspected in Chrome at 1280px and 390px wide.
- **Not yet verified:** a real `llama-bench` run against a real GGUF file. The machine this was built on has neither llama.cpp nor any model files, so every number in `examples/dry-run` is synthetic. The parsing of `llama-bench -o json` output is tested against a captured payload, not against a live binary. The first real run is the first thing to do with it.
- **Consequence:** treat `examples/dry-run` as a pipeline demonstration. It is not evidence about any machine.

## Limitations

- **Results are not comparable across llama.cpp versions.** A new build can change both prompt and generation throughput by double-digit percentages. Every row records its build; compare within one build, or rerun.
- **Laptops throttle.** A 20-model sweep on a thin chassis measures the cooler as much as the CPU: later rows run slower than earlier ones on the same hardware. Run short sweeps, on mains power, and treat the last rows with suspicion. `ram_peak_gb` and `tg_tok_s` for the same model recorded at different times on the same laptop can differ by 20% for this reason alone.
- **No GPU offload yet.** A GPU is detected and recorded but `-ngl` is not passed, so an Apple Silicon laptop or a machine with a discrete GPU is measured on its CPU only. On such machines these numbers understate what the hardware can do.
- **`ram_peak_gb` is the llama.cpp process's RSS high-water mark.** It excludes the OS page cache and anything else on the machine, and it is sampled, not metered. It is the number to compare between models, not a guarantee of what will fit next to your browser.
- **The fit decision uses measured runs only.** A model that fails to load is reported on the console and not stored, so the page shows what ran, not a complete map of what will not. Absence from the table is not proof that a model does not fit.
- **Quantisation and parameter count come from the filename** unless overridden. Rename a file and the table will believe the new name.
- **Hardware classes are coarse.** `laptop-16gb` lumps together machines with very different memory bandwidth, which is the property that actually governs generation speed. That is deliberate: it keeps rows comparable enough to be useful, and the per-row CPU column keeps the difference visible.
- **One process at a time.** There is no scheduling or parallel benchmark mode; runs are sequential by design so they do not steal bandwidth from each other.

## License

MIT. See [LICENSE](LICENSE).
