# Builds the stripped binary to hand out: target\dist\suminagashi.exe.
#
# The C runtime is linked in statically, so the exe runs on a PC without the
# Visual C++ Redistributable (vcruntime140.dll).
#
# Panic messages name the source file they come from, and for dependencies
# and the standard library that is a path into your cargo registry or rustup
# toolchain, under your home folder. This rewrites those paths (and this
# checkout's) to short neutral names, so the binary doesn't carry your user
# name. Extra arguments go to cargo.
#
#   .\dist.ps1
#   powershell -ExecutionPolicy Bypass -File dist.ps1

$ErrorActionPreference = 'Stop'
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
$cargoHome = (Resolve-Path $cargoHome).Path.TrimEnd('\')
$sysroot = (rustc --print sysroot).Trim().TrimEnd('\')
$here = $PSScriptRoot.TrimEnd('\')

# Encoded flags are separated by 0x1f, so paths with spaces survive.
$sep = [char]0x1f
$env:CARGO_ENCODED_RUSTFLAGS = @(
    "-Ctarget-feature=+crt-static"
    "--remap-path-prefix=$sysroot=rust"
    "--remap-path-prefix=$cargoHome=cargo"
    "--remap-path-prefix=$here=suminagashi"
) -join $sep

cargo build --profile dist @args
exit $LASTEXITCODE
