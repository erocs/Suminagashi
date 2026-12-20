# Suminagashi

A desktop app for paper marbling, in the Turkish **ebru** and Japanese
**suminagashi** traditions. It is a physical simulation rather than a paint
program. Drops of paint float on a bath as films that never blend. Each film
pushes on its neighbours with the surface pressure its dispersant gives it, and
the tools work by moving the water underneath. When the pattern is ready, lay
a sheet of paper on the bath and lift off a print.

## What it models

- **Films that never mix.** Every drop is a floating film with an outline of
  its own. However it is combed and stretched, its edge stays sharp and colours
  never blend. A new drop opens a hole in whatever it lands on, pushing older
  colours outward into rings and veins.
- **Competing bubbles.** Each film behaves like a 2D gas of surfactant around a
  hard core of paint. Films and the open bath share one surface pressure. Strong
  drops open up, weaker colours are squeezed into thin dark veins, and a drop
  that can't push hard enough against a crowded bath sinks.
- **Dispersants.** Ox gall, Photo-Flo and pine resin each have their own
  strength, and more or less of each can be mixed in. Too little and the drop
  sinks; too much and the film races out pale and full of pinholes.
- **Paint body.** Watery or thick paint changes the drop size, how fast it
  spreads and how deep its colour is. Paint that is too thick only partly
  floats.
- **The bath.** Plain water (suminagashi) keeps drifting and swirling.
  Carrageenan size holds the paint and slows quickly. Kitre (gum tragacanth)
  stops dead. A custom bath has its own viscosity, drag and air drafts.
- **A tired bath.** A drop brings more dispersant than its film holds. The spare
  slowly dissolves into the water, so later drops spread less and weak paint
  sinks. Skimming the bath starts it fresh.
- **Colour.** Pigments absorb and scatter light. Transparent indigo, sumi and
  opaque zinc white all come from the same model, and squeezed veins look
  darker because the paint in them is thicker.
- **Real failure modes.** Drops can sink, partly sink, or break into pinholes.
  **Forgiving** mode keeps the physics but never lets a drop sink.

## Building and running

You need Rust 1.95 or newer.

```sh
cargo run --release
```

The release build is the one to use: the simulation runs on the CPU and is
slow without optimisation.

### A build to hand out

```powershell
.\dist.ps1
```

This builds `target\dist\suminagashi.exe` with the `dist` profile:
no debug info or symbols, with whole-program optimisation. It takes several
minutes. The C runtime is linked in, so the exe doesn't need the Visual C++
Redistributable. The script also rewrites the source paths that Rust puts into
panic messages, so the exe doesn't contain your home folder or user name. Share
the exe on its own; the `.pdb` beside it holds the symbols and is only for
reading crash reports.

## Using it

### Tools

| Key | Tool | Use |
| --- | --- | --- |
| D | Pipette | Click to drop paint; hold longer for a bigger drop. Shift drops on the last drop's centre. |
| B | Brush | Click to flick a spray of drops (ebru fırçası); drag to keep flicking. |
| S | Stylus | Drag to draw the stylus (biz) through the bath. Shift keeps it straight. |
| C | Comb | Drag to pull a comb (tarak) that spans the tray. Shift keeps it straight. |
| F | Breath | Drag to blow across the surface. |

The pipette can hold up to 12 pipettes at once, in a **row** or a **ring**
(optionally with one more in the middle). All of them drip the chosen paint.
With several pipettes the mouse wheel turns them (Shift for fine steps) and
Ctrl+wheel zooms. **Alternate with clear** makes every other drop clear
dispersant, which pushes the ink into suminagashi rings.

### Patterns

Classic passes run as visible tool paths. The arrow buttons set the direction,
and Esc stops a pass.

- **Gel-git:** a rake pulled back and forth across the tray.
- **Comb:** one wall-to-wall pass of the comb.
- **Spiral (şal / bülbül yuvası):** a spiral out from the centre.
- **Round rectangle:** rings that grow into the shape of the tray.

The line pitch and size sliders set how close the lines are and how far the
spiral and round rectangle go.

### Paints

The palette holds ebru pigments (indigo, yellow ochre, red earth, burnt
sienna, raw umber, lamp black, zinc white, rose, verdigris), suminagashi inks
(sumi, ai, shu) and clear dispersant. Each paint's recipe sets its pigment,
body, dispersant and dose. The colour wheel mixes any colour. Hovering a paint
shows how far it will spread on the bath right now, or why it would sink.

### Bath, paper and prints

- **Skim clean** (Ctrl+N) takes every film and all contamination off the bath.
- **Lift print** lays a sheet on the bath and lifts it, taking the films with
  it. The print is mirrored, as a real one is.
- The paper can be white, cream or buff, alum-treated or not (untreated paper
  prints faint and patchy). It can also have air trapped under it, which leaves
  bare specks.
- Prints collect in a gallery and save as PNG (with the paper) or SVG (vector
  outlines of every film).

### View and shortcuts

| Input | Action |
| --- | --- |
| Mouse wheel | Zoom |
| Middle drag, or Space + drag | Pan |
| Home | Fit the whole tray |
| P | Pause or resume the bath |
| Ctrl+Z / Ctrl+Y | Undo / redo |
| Ctrl+N | Skim clean (new painting) |
| Ctrl+S / Ctrl+O | Save / open a session (`.sumi`); a session file can also be dropped on the window |
| Esc | Stop a running pattern |

## Headless runs

Given `--scenario` or `--load`, the program runs without a window. It renders
the result to a PNG and can also save a print, an SVG or a session:

```sh
cargo run --release -- --scenario battal --out out/battal.png
cargo run --release -- --load painting.sumi --print out/print.png --paper cream,untreated
```

| Option | Meaning |
| --- | --- |
| `--scenario <name>` | Run a built-in script (see below) |
| `--load <file.sumi>` | Load a saved session |
| `--out <file.png>` | Picture of the bath (default `out/<name>.png`) |
| `--size <W>x<H>` | Size of that picture (default 1600x1160) |
| `--save <file.sumi>` | Save the result as a session |
| `--print <file.png>` | Lift a print and save it |
| `--print-width <W>` | Width of the print in pixels |
| `--paper <words>` | Paper for the print: any of `white`, `cream`, `buff`, `alum`, `untreated`, `bubbles` |
| `--svg <file.svg>` | Vector outlines of every film |

Scenarios:

| Name | What it shows |
| --- | --- |
| `rings` | Suminagashi rings: sumi and clear dropped in turn on water |
| `row-rings` | Five pipettes in a row; the ring sets flatten where they meet |
| `ring-rings` | Six pipettes around one in the middle; the middle set presses the others into petals |
| `breath` | Rings blown across the water |
| `battal` | An ebru ground of three colours with more and more gall; the first comes out veined |
| `gelgit-comb` | A battal ground, gel-git, then combed |
| `bouquet` | A battal ground combed into a bouquet with a wavy comb |
| `spiral` | A battal ground drawn into a spiral |
| `round-rect` | A battal ground drawn into growing round rectangles |
| `sink` | Paint sinking on a crowded bath |
| `pale` | The same paint with more and more Photo-Flo: paler and full of pinholes |

## How it works

- **Ink (`src/sim/contour.rs`, `region.rs`, `jaffer.rs`).** Every film is one
  closed outline that the flow carries. Outlines refine where the flow bends
  them and thin out where it doesn't, and they never cross. A landing drop opens
  its disc with the exact area-preserving map of Lu and Jaffer. Threads stretched
  too thin to see are pinched off (`pinch.rs`).
- **Surface chemistry (`src/sim/eos.rs`, `paint.rs`, `bath.rs`).** Each film has
  a Langmuir equation of state with a hard core. One shared pressure is found so
  that the films and the open bath exactly fill the tray. Each film then relaxes
  toward its own equilibrium area.
- **Fluid (`src/sim/flow.rs`, `poisson.rs`, `raster.rs`, `nearfield.rs`).** The
  surface velocity is solved on a 512×360 grid of about 1 mm cells. The solve has
  viscosity and bottom drag from the bath, and the tools as moving tines. A
  projection, done with a DCT Poisson solve, gives the flow the spreading and
  shrinking the films ask for. Drops too small for the grid are worked out
  exactly instead.
- **Rendering (`src/render`).** The GPU fills the outlines with stencil-and-cover
  and multisampling (wgpu), and draws pigment colour by absorption and
  scattering. Prints (`src/print`) add paper texture, uneven take-up and
  optional air specks.
- **App (`src/app.rs`, `engine.rs`).** The UI is egui. The simulation runs on
  its own thread with undo history and session save/load.

## Tests

```sh
cargo test --release
```

The unit tests check the physics:

- areas are conserved and drops spread to their closed-form radii;
- combing never makes outlines cross;
- weak paint sinks on a crowded bath;
- patterns left alone keep their shape;
- runs are deterministic.

The UI tests drive the app offscreen and are ignored by default:

```sh
cargo test --release -- --ignored ui_walkthrough colour_wheel_mixes_the_selected_paint
```

## License

BSD 2-Clause. See [LICENSE.md](LICENSE.md).
