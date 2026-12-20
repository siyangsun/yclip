# yclip

A low-latency CLAP/VST3 clipper in Rust. It uses a smooth quintic soft knee with ADAA,
level-dependent asymmetry and a knee that tightens on transients, plus optional 2x
oversampling (off by default). The oversampling filters are linear-phase and the dry path is
delayed to match, so Mix, parallel and sends stay phase-aligned.

## Build

    cargo install cargo-nice-plug --locked
    cargo nice-plug bundle yclip --release

Bundles land in `target/bundled/`. CI: run the "Build" workflow manually from the Actions tab.
