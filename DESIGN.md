---
name: LogPulse
description: Ask the logs and watch the evidence arrive. Clear glass over black for chat, a macOS-style terminal for the same conversation.
colors:
  ink: "#000000"
  fg: "#f5f5f7"
  fg-2: "#a1a1a6"
  fg-3: "#86868b"
  rule: "rgb(255 255 255 / 0.09)"
  accent: "#3291ff"
  accent-soft: "#6eb0ff"
  ok: "#30d158"
  warn: "#ffd60a"
  bad: "#ff453a"
  composer-fill: "#1c1c1e"
  term: "#0c0c0d"
  term-chrome: "#2a2a2c"
  term-fg: "#d4d4d6"
  term-dim: "#8e8e93"
  term-green: "#32d74b"
  term-cyan: "#5ee0f5"
  term-yellow: "#ffd426"
  term-red: "#ff5f57"
typography:
  display:
    fontFamily: "Geist Variable, -apple-system, BlinkMacSystemFont, Segoe UI Variable, system-ui, sans-serif"
    fontSize: "clamp(44px, 7vw, 76px)"
    fontWeight: 600
    lineHeight: 1.02
    letterSpacing: "-0.035em"
  headline:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "clamp(16px, 1.9vw, 22px)"
    fontWeight: 400
    lineHeight: 1.4
    fontFeature: "'tnum'"
  title:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.65
    fontFeature: "'ss01', 'cv11'"
  body-small:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.625
  label:
    fontFamily: "Geist Variable, system-ui, sans-serif"
    fontSize: "12px"
    fontWeight: 500
  mono-step:
    fontFamily: "Geist Mono Variable, ui-monospace, SF Mono, Menlo, Consolas, monospace"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: "20px"
  mono-meta:
    fontFamily: "Geist Mono Variable, ui-monospace, monospace"
    fontSize: "12px"
    fontWeight: 400
    fontFeature: "'tnum'"
  terminal:
    fontFamily: "Geist Mono Variable, ui-monospace, SF Mono, Menlo, Consolas, monospace"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: "'liga' 0"
rounded:
  inline: "6px"
  terminal: "11px"
  row: "16px"
  capsule: "22px"
  menu: "24px"
  card: "28px"
  pill: "9999px"
spacing:
  chip-gap: "8px"
  turn-inner: "20px"
  card-pad: "24px"
  card-pad-mobile: "20px"
  turn-gap: "48px"
  column: "760px"
components:
  button-send:
    backgroundColor: "{colors.accent}"
    textColor: "#ffffff"
    rounded: "{rounded.pill}"
    size: "44px"
  button-send-hero:
    backgroundColor: "{colors.accent}"
    textColor: "#ffffff"
    rounded: "{rounded.pill}"
    size: "48px"
  button-stop:
    backgroundColor: "#ffffff"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    size: "44px"
  chip:
    textColor: "{colors.fg}"
    rounded: "{rounded.pill}"
    height: "40px"
    padding: "0 20px"
  chip-small:
    textColor: "{colors.fg}"
    rounded: "{rounded.pill}"
    height: "32px"
    padding: "0 16px"
  segment-active:
    backgroundColor: "{colors.accent}"
    textColor: "#ffffff"
    rounded: "{rounded.pill}"
    height: "40px"
    padding: "0 16px"
  composer:
    backgroundColor: "{colors.composer-fill}"
    textColor: "{colors.fg}"
    rounded: "{rounded.pill}"
    height: "64px"
    padding: "0 10px 0 24px"
  composer-hero:
    backgroundColor: "{colors.composer-fill}"
    textColor: "{colors.fg}"
    rounded: "{rounded.pill}"
    height: "72px"
    padding: "0 12px 0 28px"
  card:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.fg}"
    rounded: "{rounded.card}"
    padding: "{spacing.card-pad}"
  user-capsule:
    textColor: "{colors.fg}"
    rounded: "{rounded.capsule}"
    padding: "10px 20px"
  finding-chip:
    textColor: "{colors.fg}"
    rounded: "{rounded.pill}"
    padding: "8px 16px"
  top-bar:
    rounded: "{rounded.pill}"
    height: "64px"
  terminal-window:
    backgroundColor: "{colors.term}"
    textColor: "{colors.term-fg}"
    rounded: "{rounded.terminal}"
    padding: "12px 20px"
  terminal-chrome:
    backgroundColor: "{colors.term-chrome}"
    textColor: "#c7c7cc"
    height: "38px"
    padding: "0 16px"
---

# Design System: LogPulse

## Overview

**Creative North Star: "Glass Over the Console"**

LogPulse is one conversation shown in two worlds that share a black ground. The **chat world** is clear Apple-style liquid glass floating over flat `#000`. The glass has almost no tint, so you see it as a lit rim, a bright inner line and the way content bends behind it. The **terminal world** is an original macOS-style terminal window, with traffic lights, a centred title, Geist Mono at 15px and ANSI colour. Both views read the same turns. A pill toggle in the top-right corner swaps between them, and the incoming view sweeps in from the right edge.

The system is sparse because it has to be read off a projector. White and grey type sits on black, one blue marks the thing you can act on, green marks what has been verified, and red marks only what failed. Content cards sit flat in the reading flow. Only the controls you type into or navigate with (top bar, composer) float. The bar that content scrolls under is frosted so that text behind it never competes. The terminal is the one place with an OS-style drop shadow, because a window is the native material of that world.

**Key Characteristics:**
- Flat `#000` ground in both worlds. Never a gradient, never a light mode.
- Clear glass in the flow: tint 0.10 to 0.14, blur 0, a white rim at 34% alpha, refraction 1.4, dispersion 0.06. Frosted glass (tint 0.62 to 0.72, blur 12 to 14) only where content scrolls underneath.
- Every control is a full pill. Content cards use 28px corners. The terminal window uses 11px.
- Geist for the interface. Geist Mono only for agent steps, IDs, slash commands, cost, and the whole terminal.
- One accent (`accent`) for selection, send and links. Green means verified. Red means failure.
- Views switch with a sweep from right to left. Reduced motion makes the swap instant.

## Colors

A near-monochrome palette (white, three greys and black), with one blue accent and three status hues. The terminal has its own ANSI-style set.

### Primary
- **Signal Blue** (`accent`): the selected segment in every pill tab group, the send button, the wordmark pulse line, timeline strokes and area fills, running-step dots, the text caret, the focus ring, and text selection at 42% alpha.
- **Soft Signal** (`accent-soft`): only the hover state of ID links. A lighter blue so a hovered link stays readable at small mono sizes.

### Status
- **Verified Green** (`ok`): the done check on agent steps, the dot on verified findings, and "ok" bars.
- **Caution Yellow** (`warn`): WARN levels, timeout and warning templates, and findings that are pending or proposed.
- **Fault Red** (`bad`): FATAL levels, error templates, rejected findings, failed steps, error lines, and the anomaly markers on the timeline.

### Neutral
- **Pure Black** (`ink`): the ground of every view and the interior of every glass surface.
- **Paper White** (`fg`): primary text and values.
- **Graphite** (`fg-2`, 8.6:1 on black): secondary text such as the stats line, card sub-heads, step agents' delegation lines, and prose descriptions.
- **Ash** (`fg-3`, 5.9:1 on black): tertiary text such as table headers, mono meta, cost trails, placeholders, and the argument part of a step call.
- **Hairline** (`rule`): the only line that is not a glass rim. Used for table row rules and section dividers.
- **Composer Fill** (`composer-fill`, at 80%): the opaque backing under the composer pill, so typed text stays legible over scrolled content.

### Terminal
- **Console Black** (`term`), **Window Chrome** (`term-chrome`), **Console Text** (`term-fg`) and **Console Dim** (`term-dim`) form the window. Dim carries box-drawing rules, the login line, the ASCII banner and secondary columns.
- **Prompt Green** (`term-green`): the `logpulse ~ dataset ❯` prompt, verified ticks, and the live service mode.
- **Data Cyan** (`term-cyan`): anomaly and finding IDs, block sparklines, and driver/level bars.
- **Warn Yellow** (`term-yellow`): WARN, stub mode, and the "costs $" note in help.
- **Fault Red** (`term-red`): FATAL, error classes, rejected findings, `error:`, offline mode, and the "agent busy" note.

### Named Rules
**The One Blue Rule.** `accent` is the only chromatic colour that means "act here". It never decorates. If a blue element can't be clicked, selected or watched as it runs, it shouldn't be blue.

**The Red Means Broken Rule.** Red appears only for failure: FATAL, error, rejected, offline, and anomaly markers. It is never used for emphasis, branding or "important". Among log levels, only FATAL is red in both worlds (WARNING is yellow; ERROR, SEVERE and FAILURE stay default), so a judge reading a level histogram sees the one level the BGL story turns on. Outside level labels, red still marks failure states: error-class templates, rejected findings, failed steps, `error:` lines, offline mode and anomaly markers.

**The Two Palettes Rule.** Chat tokens never appear inside the terminal, and terminal tokens never appear in the chat. The worlds use the same hues for the same meanings but keep separate values. Terminal hues are slightly brighter so they read on `term`.

## Typography

**Display Font:** Geist Variable (with -apple-system, Segoe UI Variable, system-ui)
**Body Font:** Geist Variable, with stylistic sets `ss01` and `cv11` on at the root
**Label/Mono Font:** Geist Mono Variable (with ui-monospace, SF Mono, Menlo, Consolas)

**Character:** A tight, SF-like grotesk for everything a person reads, and a mono that marks everything a machine produced (tool calls, IDs, commands, money, and the terminal itself). The switch to mono is the signal, so it is never decorative.

### Hierarchy
- **Display** (600, clamp 44 to 76px, 1.02, -0.035em): the one empty-state headline, "Ask your logs." Appears only once per view.
- **Headline** (400, clamp 16 to 22px, tabular): the stats line under the display.
- **Composer input** (19px hero, 17px dock): switches to mono as soon as the value starts with `/`.
- **Wordmark** (600, 19px, -0.02em, white) next to the blue pulse glyph.
- **Title** (600, 15px, -0.01em): card heads. Markdown h4 uses 16px.
- **Body** (400, 16px, 1.65, max 68ch): agent prose. Bold runs are white at 600.
- **Body small** (14px, relaxed, max 60 to 70ch): card descriptions, command list descriptions, chip text.
- **Label** (500, 12px, `fg-3`): table headers and chart footnotes. Section sub-heads inside cards are 13px at 500 in `fg-2`.
- **Mono step** (13px / 20px): the agent step trail. Meta and cost lines use mono 12px, tabular.
- **Terminal** (15px / 1.45, ligatures off): the whole terminal body. The window title is Geist at 13px and 600.

### Named Rules
**The Mono Is Machine Rule.** Mono marks machine output: tool names, arguments, IDs, slash commands, cost, timings, and the terminal. Human sentences stay in Geist, even inside a card about machine data.

**The Projector Floor Rule.** Terminal text is 15px on desktop, and chat body is never below 16px. Nothing a judge needs to read goes under 12px.

**The Sentence Case Rule.** The chat world has no uppercase labels and no tracking-widened eyebrows. Headings are sentence case at weight 600. In the terminal, uppercase bold section heads (DRIVERS, LOG LINES) and table headers are native TUI conventions, and they stay in that world.

## Layout

**Chat, empty state:** a single centred stack, max 860px wide, vertically centred. In order: the display headline, the stats line (20px below), the hero composer (40px), the suggestion chips (24px, 8px gaps, wrapping), a cost note (24px), and the default-dataset tabs (48px). The wordmark is fixed at 30px from the top and 34px from the left (20px on mobile).

**Chat, conversation:** a floating top bar inset 16px from the viewport edges, 64px tall. The wordmark sits on the left and the dataset tabs are absolutely centred (hidden below `md`). The view toggle is fixed top-right at 24px and 30px, above every layer. The conversation is one centred column (`column`, 760px) with 120px of top padding to clear the bar and 150px of bottom padding to clear the docked composer. Turns sit 48px apart and the parts of a turn 20px apart. The composer docks 24px from the bottom, at the same 760px width.

**Terminal:** the window is centred with 88px of top clearance for the toggle. It is up to 1180px wide and min(100dvh - 128px, 860px) tall. Zoom (green light) fills the width at 100dvh - 112px. The body measures its own character grid, and output (box tables, bars, sparklines) reflows to the column count, which shows in the title as `cols×rows`.

**Responsive:** below 640px, cards pad 20px instead of 24px, the composer placeholder gets shorter, command descriptions hide, and the terminal fills the screen with 8px margins.

## Elevation & Depth

Depth comes from glass, not shadow. In the chat world, surfaces don't cast visible shadows on black. The glass engine adds a faint ambient shadow, but on black it shows mostly as the rim. A surface reads as raised because its rim is lit and the content behind it refracts. Content cards use the same clear optics, but they sit in the flow and scroll with the conversation. Only the top bar and composer stay in place while content passes underneath. The top bar and the docked composer are frosted for that reason, and the composer also has an opaque backing.

### Shadow Vocabulary
- **Glass ambient** (`box-shadow: 0 16.5px 36px rgba(0,0,0,0.08), 0 26.4px 55.9px rgba(0,0,0,0.08)`): built into every glass card by the vendored kit. Never add your own.
- **Terminal window** (`box-shadow: 0 0 0 1px rgb(255 255 255 / 0.13), 0 28px 70px rgb(0 0 0 / 0.9), 0 10px 24px rgb(0 0 0 / 0.6)`): the one OS-style lift, made of a hairline ring and a deep soft drop. Used only on the terminal window.

### Named Rules
**The Only Glass Floats Rule.** Fixed, floating elements are glass: the top bar, the composer, the view toggle, and the slash-command menu. Cards, chips and capsules are also glass but scroll with the content. Nothing floats that isn't glass.

**The Clear In The Flow Rule.** Glass that scrolls with the content (cards, capsules, chips) uses `blur: 0` and tint 0.10 to 0.14, so the black stays black inside. Glass that live content passes under is frosted so the text behind it never competes: the top bar and the docked composer use tint 0.62 and blur 14, and the slash-command menu uses tint 0.72 and blur 12. Nothing in between.

## Shapes

There are three families of corners. Every control is a **full pill** (`pill`): the top bar, composer, send and stop buttons, chips, segmented tabs, finding chips, and bar-chart tracks. Content containers are **softly rounded rectangles**: cards at 28px, the slash menu at 24px, user message capsules at 22px, and menu rows at 16px. Inline code and ID pills are 6px or fully round. The terminal window uses a **tight OS radius** (11px) with 12px circular traffic lights. Glass rims are the only borders, except for the hairline `rule` between table rows, and the composer's 1px border at 20% white that backs its glass.

## Components

### Buttons
Round and tinted. A button's colour is its meaning.
- **Shape:** circle or pill (`pill`).
- **Send:** a filled `accent` circle with a white up-arrow (stroke 2.4), 44px when docked and 48px in the hero. While the input is empty it stays fully blue and only the arrow dims to 55%.
- **Stop:** the same circle in white with a black filled square. It replaces Send while the agent runs. Escape also stops the agent.
- **Chips (GlassButton default):** clear glass pills with white 500-weight text. 40px (`md`) in the empty-state suggestions and 32px (`sm`) for card follow-up actions. Slash-command chips are set in mono.
- **Focus:** a 2px `accent` ring with a 2px offset everywhere, both global `:focus-visible` and the kit's ring.

### Segmented tabs
- **Style:** a pill track at 8% white with a 4px inset. The active segment is a full-pill `accent` fill with white 600-weight text, and inactive segments are white at 80%.
- **Use:** dataset (BGL / OpenStack, `lg`), view toggle (icons only at 18px, `lg`), and in-card switches like metric and sort (`sm`, using the kit's default highlight).

### Cards / Containers
- **Corner Style:** 28px (`card`).
- **Background:** clear glass over black (tint 0.10, blur 0, optics `CLEAR_ON_BLACK`).
- **Shadow Strategy:** glass ambient only. See Elevation & Depth.
- **Border:** the glass rim. Rows inside use the `rule` hairline.
- **Internal Padding:** 24px (20px on mobile). A card head (15px title, optional mono 12px meta, right-aligned control) sits 16px above the content.
- **Never nested.** One card per result.

### Inputs / Fields
- **Composer:** a 64px pill (72px in the hero) with a `composer-fill` backing at 80%, a 20% white border and a glass layer on top. The layer is frosted (tint 0.62, blur 14) when docked and clear (tint 0.12, blur 0) in the empty-state hero, where nothing passes under it. The caret is `accent`. The placeholder is in `fg-3`. Typing `/` switches the input to mono and opens the command menu: above the docked composer, below the hero. The selected row is a 9% white fill with 16px corners.
- **Terminal prompt:** a hidden real input under a drawn block cursor. The cursor is a solid `term-fg` block that blinks at 1.06s in steps while focused, and becomes a 1px outline box when blurred.

### Navigation
- **Top bar:** frosted glass pill (tint 0.62, blur 14, `CLEAR_ON_BLACK` rim), 64px, with the wordmark on the left and the dataset tabs centred. The view toggle sits outside the bar, fixed top-right, and is marked to stay put during the sweep.

### Agent step trail (signature)
A mono 13px ordered list that streams live. Each line reads `agent · tool(args)`, with the agent in `fg-3`, the tool in `fg` and the args in `fg-3`. It ends in a green check, a red cross, or a pulsing 6px `accent` dot while the step runs. Delegation lines use a corner-down-right arrow. Only the last six steps show, behind an "N earlier steps" expander. The turn ends with a mono 12px tabular cost line: `$0.42 · 9 turns · 38s`.

### Finding chip (signature)
A clear glass pill containing an 8px status dot (green verified, yellow pending, red rejected), the mono finding ID, the status in `fg-2`, and the title truncated at 36ch. Clicking it opens `/findings`.

### User capsule
A right-aligned clear glass capsule (22px corners, at most 85% of the column width) holding the question at 16px, or the command in mono at 15px.

### Charts
SVG drawn for the system. The timeline is a 1.6px `accent` line over an `accent` gradient fill (28% to 0%) on 7% white gridlines, with mono 11px tabular axis labels. Anomaly markers are dashed red stems topped by a black-filled red ring, and clicking one opens its evidence. Bars are 8px full-pill tracks at 7% white, filled by tone.

### Terminal window (signature)
A 38px `term-chrome` title bar with a black hairline beneath it. It has three 12px traffic lights (close returns to chat, zoom fills the screen, and the glyphs show on hover) and a centred 13px title in the form `logpulse — ask|agent — cols×rows`. On first open the body prints a login line, a dim ASCII LOGPULSE banner, the service mode, and `help`. Output is drawn as text: box tables (`┌─┬─┐`) with bold white headers, block sparklines (`▁▂▃▅█`), and eighth-block bars, all in cyan.

### View sweep (signature motion)
Toggling views runs Liquid Glass UI's `sweepPage` from the right edge, starting at the toggle. The tune is a quick turn: gather 160ms, snap 260ms, release 520ms, run 1100ms, no ripple. Without WebGL2, a View Transition reveals the new view with `clip-path: inset(0 0 0 100%)` going to 0 over 720ms, while the old view drifts 12% left and dims to brightness 0.4 with a 2px blur. Both use `cubic-bezier(0.16, 1, 0.3, 1)`. With reduced motion the swap is instant.

### Motion vocabulary
- **Settle:** new conversation content fades up from 6px with a 3px blur over 420ms.
- **Pulse dot:** a running step pulses opacity 0.35 to 1 over 1.2s.
- **Caret blink:** 1.06s in steps.
- All three switch off under reduced motion.

## Do's and Don'ts

### Do:
- **Do** keep every view on flat `#000`, and keep in-flow glass clear (tint 0.10 to 0.14, blur 0, `CLEAR_ON_BLACK` optics).
- **Do** use the vendored Liquid Glass UI components verbatim, customising them only through props and classes (`tint`, `blur`, `optics`, `highlightClassName`, `rounded-*`).
- **Do** make every control a full pill, and every content card a 28px rounded glass card that is never nested.
- **Do** set machine output in Geist Mono (steps, IDs, commands, cost) and human sentences in Geist.
- **Do** keep the terminal at 15px Geist Mono with ligatures off, and draw its tables, bars and sparklines as text that reflows to the measured column count.
- **Do** switch views with the sweep from the right, and fall back to the clip-path sweep, then to an instant swap.
- **Do** end every agent turn with its mono cost line.

### Don't:
- **Don't** use `accent` for anything that can't be acted on, selected, or watched as it runs.
- **Don't** use red for anything except failure (FATAL, error, rejected, offline, anomaly markers).
- **Don't** frost glass that scrolls with the content. Frosting is only for surfaces that live content passes underneath (top bar, docked composer, command menu).
- **Don't** add borders other than glass rims and the 9% white `rule` hairline.
- **Don't** add drop shadows in the chat world. The terminal window's OS shadow is the only one.
- **Don't** use uppercase or letter-spaced labels in the chat world. They belong only to the terminal's native TUI headings.
- **Don't** bring chat tokens or glass into the terminal window, or ANSI colours into the chat.
