# Design tokens

All web UI styling (Studio and the Inkling Remote phone app) is built on the tokens in
[`gwc_assets/src/tokens.css`](../gwc_assets/src/tokens.css). It is loaded before `app.css` and
`mobile.css` on every page. That covers the whole design language: color, type, spacing, sizes,
radii, borders, focus, shadows, glass, text rhythm, opacity, layers, motion and interaction.
`tokens.css` is the only file that holds raw design values. Feature CSS composes tokens, so
everything aligns and swaps themes automatically. `go test ./internal/designtokens/` enforces this.

## Layers

| Layer | Names | Who may use it |
| --- | --- | --- |
| Reference | `--ref-*` (palette: ink, paper, teal, violet, rose, amber, green, sky…) | `tokens.css` only |
| Semantic | `--bg`, `--surface*`, `--text*`, `--accent*`, `--line*`, `--danger*`… | all feature CSS |
| Scales | `--text-*`, `--weight-*`, `--r-*`, `--space-*`, `--z-*`, `--t-*`, `--ease-*` | all feature CSS |

Semantic colors are defined once with `light-dark()`. The theme is just `color-scheme` on `<html>`:
no `data-theme` follows the system, and `data-theme="dark"` or `"light"` forces it. To add a color,
add a reference value if the palette lacks it, then a semantic token with both theme values.

## Semantic colors

| Token | Use |
| --- | --- |
| `--bg`, `--bg-glow-1/2` | page canvas and its ambient glows |
| `--surface`, `--surface-2`, `--surface-3`, `--surface-glass` | cards, raised areas, controls, translucent bars |
| `--line`, `--line-strong` | hairlines and borders |
| `--text`, `--text-2`, `--text-3` | primary, secondary, tertiary text |
| `--accent`, `--accent-strong`, `--accent-text`, `--accent-ink` | brand fill, hover/pressed, accent-colored text, text on an accent fill |
| `--accent-soft`, `--accent-line`, `--accent-glow` | accent tints: backgrounds, borders, shadows |
| `--violet`, `--violet-soft` | secondary hue (reasoning, wake word) |
| `--danger`, `--danger-soft`, `--on-danger`, `--warn`, `--ok`, `--focus` | status and focus rings |
| `--scrim`, `--scrim-soft`, `--scrim-strong` | overlays behind drawers, panels, dialogs |
| `--shadow-1`, `--shadow-2`, `--shadow-glow` | elevation |
| `--sheen`, `--knob`, `--mask`, `--user-bubble` | button highlight, switch thumb, mask stop, the user's message bubble |

For a one-off transparency, mix a semantic token, and never write a raw color:
`color-mix(in srgb, var(--accent) 35%, transparent)`.

## Scales

- **Type:** `--text-2xs` 11.5 · `xs` 12.5 · `sm` 13 · `md` 14 · `base` 15 · `lg` 16 · `xl` 18 · `2xl` 20 · `3xl` 24 · `4xl` 26 px. Relative sizes (`em`, `rem`, `%`, `clamp()` of those) are fine for type that scales with its context.
- **Weight:** `--weight-regular` 400 · `medium` 520 · `semibold` 600 · `strong` 650 · `bold` 700 · `heavy` 780.
- **Line height:** `--leading-none` 1 · `tight` 1.2 · `snug` 1.35 · `normal` 1.5 · `body` 1.55 · `relaxed` 1.65 · `loose` 1.7 · `cjk` 1.75 (Arabic and Japanese body text).
- **Letter spacing:** `--tracking-tighter` −0.02em · `tight` −0.01em · `wide` 0.02em · `caps` 0.06em (uppercase labels) · `code` 0.3em.
- **Space:** a single 2 px grid, `--space-N` = N × 2 px (`--space-px` = 1 px; N = 1–20, 24, 30, 42, 48). It covers margins, paddings, gaps, offsets and small dimensions (dots, rails, small icons). Negative offsets are `calc(-1 * var(--space-N))`.
- **Radius:** `--r-2xs` 4 · `xs` 6 · `sm` 9 · `md` 12 · `lg` 16 · `xl` 22 · `full`. `50%`, `0` and `inherit` are fine.
- **Layers:** `--z-sticky` · `banner` · `float` · `popover` · `panel-scrim` · `panel` · `drawer-scrim` · `drawer` · `modal` · `toast` · `skip-link` · `boot`. Raw `z-index` is only for local stacking (−1 to 3).
- **Motion:** `--t-instant` (press) / `--t-fast` (hover, color) / `--t-med` (entrances) / `--t-slow` (large surfaces), with `--ease-out` / `--ease-in-out` / `--ease-spring`. Transitions must use these. Looping animation durations and `@keyframes` shapes may be literal.
- **Opacity:** `--opacity-disabled` 0.45 · `faint` 0.4 · `dim` 0.6 · `muted` 0.65 · `soft` 0.7 · `veil` 0.8. `0` and `1` are fine.
- **Breakpoints:** 640 (phone), 720 (phone app wide column), 860 (sidebar becomes a drawer), 1100 (browser panel overlays) px. CSS can't use custom properties in `@media`, so the lint allows only these.

## Borders, focus, shadows and effects

| Token | Use |
| --- | --- |
| `--border`, `--border-strong`, `--border-dashed` | the standard hairline (`--line`), the stronger control border (`--line-strong`) and a dashed placeholder outline |
| `--border-width`, `--border-width-2`, `--border-width-3` | for borders in other colors: `var(--border-width) solid var(--danger)` |
| `--focus-outline`, `--focus-outline-touch`, `--focus-offset*` | keyboard focus (2 px; 3 px on phone controls) |
| `--ring-soft`, `--ring-soft-sm`, `--ring-hairline`, `--ring-accent-inset`, `--ring-focus-inset`, `--ring-ok`, `--ring-pulse`, `--ring-none` | box-shadow outlines: focused fields and composer, image hairlines, selected cards, menu focus, the online dot |
| `--shadow-1`, `--shadow-2`, `--shadow-glow` | elevation: cards and menus; dialogs and composer; the accent halo |
| `--shadow-btn`, `--shadow-btn-hover`, `--shadow-accent`, `--shadow-accent-hover` | filled primary buttons and the send button |
| `--glow-ok`, `--glow-accent`, `--drop-accent`, `--drop-violet`, `--filter-asleep` | status glows, the mascot's drop shadows, the asleep mascot |
| `--glass`, `--glass-strong`, `--glass-plain` | backdrop blur for translucent bars, sidebars and panels |
| `--backdrop-scrim`, `--backdrop-scrim-light`, `--blur-halo`, `--blur-veil` | blur behind dialogs and drawers, the mascot halo, code flowing in behind the build veil |
| `--canvas`, `--canvas-phone` | the page background: glows layered over `--bg` |
| `--underline-offset`, `--underline-thickness*` | links |
| `--select-arrow-*` | the native select's drawn arrow |

## Component dimensions

Sizes that recur, or that define a component, are named. Use the token rather than a number:

- **Controls:** `--control-h` (inputs, compact buttons, send), `--touch` (48 px minimum touch target), `--icon-xs…xl`, `--switch-w` / `--switch-h`, `--fab-h`, `--list-row-h`.
- **Content widths:** `--prose-w` (user bubbles, dialog intros), `--narrow-w` (empty state, phone column), `--lede-w`, `--callout-w`, `--deck-w`, `--pair-w`, `--popover-w`, `--toast-w`, `--dialog-w`, `--sidebar-drawer-w`, `--settings-nav-w`, `--kv-label-w`, `--menu-min-w`, `--attachment-max-w`.
- **Heights:** `--dialog-max-h`, `--dialog-settings-h`, `--reasoning-max-h`, `--table-max-h`, `--code-max-h`, `--applet-min-h`, `--applet-build-h`, `--panel-min-h`.
- **Artwork:** `--thumb`, `--callout-icon`, `--mascot-xl`, `--mascot-xl-img`, `--boot-mark`, `--boot-bar-w`, `--boot-text-w`.
- **Phone shell:** `--phone-bar-h`, `--phone-nav-h`, `--phone-safe-top`, `--phone-safe-bottom`.
- **Layout:** `--sidebar-w`, `--browser-w`, `--content-w`, `--topbar-h`.

Percentages, viewport units, `fr`, `auto` and `min()`/`max()`/`calc()` built from tokens are fine.
If a new component needs a dimension, add a named token here rather than a number in feature CSS.

## Interaction: hover, press, list entrance

Every pressable element gives the same feedback, driven by these tokens:

| Token | Use |
| --- | --- |
| `--state-hover`, `--state-press` | translucent washes laid over a control on hover (pointer devices only) and while pressed |
| `--press-scale` / `--press-scale-icon` / `--press-scale-row` | how far buttons, icon and round buttons, and full-width rows shrink while pressed |
| `--lift` / `--lift-sm` | hover lift for cards and small raised controls |
| `--stagger-step`, `--enter-shift` | delay between list items entering, and how far each rises |

For new features, opt in with classes instead of writing new hover rules:

- **`.pressable`** on any control or row adds the state layer (a `::after` wash that sits over any background, including gradients and filled buttons) and the row press.
- **`.stagger`** on a list container makes its items rise in one after another the first time they appear (`list-in`; items past the 12th share the last delay). The fill is `backwards`, so a finished entrance never blocks the press transform.

The existing rows already use this: thread rows, menu items, disclosures, chips, segmented buttons, settings tabs, phone thread rows and the bottom navigation. So do the lists: threads, menus, tool runs, search hits, attachments and phone settings cards. Hover is gated by `@media (hover: hover)`, so touch screens never show a stuck hover after a tap. Reduced motion (system setting or Settings → Motion) removes the movement and the stagger delays.

## Playful motion and the splash

The app has a light, quirky personality, built on `--ease-bounce` (playful overshoot), `--ease-in`
(exits), `--t-playful` (one-shot flourishes), `--tilt` / `--tilt-scale` (icons lean when pointed
at) and the splash tokens (`--t-splash-exit`, `--splash-mascot`, `--splash-bar-w`, `--splash-blob`).

- **Splash** (both page shells, before WebAssembly mounts):
  - drifting ink blobs, rising bubbles, a mascot that drops in with squash and stretch;
  - a wordmark that hops in letter by letter, and rotating status lines in the user's language;
  - a real download-progress bar, using `Content-Length`, or `X-Decoded-Length` from the gateway when the bundle is compressed;
  - an ink-wipe exit (`hideBootScreen`), skipped under reduced motion.
- **Flourishes:**
  - messages spring or swing in; icons tilt on hover; the copied tick and finished tool chips pop;
  - failed tools and banner icons wobble; invalid fields shake; checkboxes pop;
  - toasts, dialogs, menus and banners land with a bounce; reminders ring their bell;
  - the mascot jiggles when poked; the model dot has a heartbeat while waking.
- **Phone:** screens slide in the direction you're going (mirrored for right-to-left), the active tab hops, and the new-chat button nudges now and then.

New motion should reuse these tokens and keyframes. Every flourish is one-shot or slow, and the
reduced-motion setting (system or Settings → Motion) switches all of it off.

## Rules (enforced)

`internal/designtokens` fails the build when feature CSS (anything other than `tokens.css`) uses:

- a raw color (hex, `rgb()`, `hsl()`, `white`/`black`);
- a raw pixel value in spacing, sizes, grid tracks, offsets, borders, outlines, shadows, filters, backgrounds, masks or link decoration;
- a raw font size, weight, line height, letter spacing, radius, opacity, transition duration, or `z-index` above local stacking;
- a breakpoint outside 640/720/860/1100;
- a custom property *defined* outside `tokens.css`, `--ref-*` used outside it, or any `var(--name)` that isn't defined anywhere.

Declarations are checked whole, including ones that wrap across lines. `@keyframes` keep literal
motion shapes but are still checked for colors. If a line genuinely needs an exception, add a
comment containing `token-exempt` and the reason on that line (today only the reduced-motion
overrides use it).

## Applets

Sandboxed applets receive the page's tokens over `postMessage`, resolved to plain `rgb()` values
(`appletThemeMessage` in `frontend/dom.go`), as `--ink-*` custom properties. Applet snippets and
charts use `var(--ink-text)`, `var(--ink-surface2)` and so on, so they follow the theme too.
