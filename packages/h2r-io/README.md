# h2r-io

Read-only access to the packages that h2r-bench distributes (demo, robot, task, suite), the
method-rollout package, the compact array archives of evaluation records (`h2r_io.arrays`), and the
client side of the `h2r-evaluation-v2` protocol. It depends only on NumPy and the standard library
(Python >= 3.10), so a method installs it into its own environment without the bench and its
dependencies.

```bash
uv add "h2r-io @ git+https://github.com/DexRetargetBench/h2r-bench.git@h2r-io-v0.2.0#subdirectory=packages/h2r-io"
# or: pip install "h2r-io @ git+https://github.com/DexRetargetBench/h2r-bench.git@h2r-io-v0.2.0#subdirectory=packages/h2r-io"
```

Pin a tag (`h2r-io-v<version>`) so the reader matches the formats of the tasks you evaluate on. The
formats are specified in [docs/formats.md](../../docs/formats.md), the protocol in
[docs/integrate-a-method.md](../../docs/integrate-a-method.md).
