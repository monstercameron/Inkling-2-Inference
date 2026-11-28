// Package designtokens enforces the design-token rules for the web UI's CSS
// (gwc_assets/src). tokens.css is the only file with raw design values; the
// tests fail when feature CSS bypasses it:
//
//   - colors: no hex/rgb()/hsl() or white/black; use semantic tokens, or
//     color-mix(in srgb, var(--token) N%, transparent) for a one-off alpha
//   - type: --text-*, --weight-*, --leading-*, --tracking-* (relative sizes are fine)
//   - spacing, sizes, grid tracks, offsets: --space-* and component dimensions
//   - borders, outlines, focus: --border*, --focus-*; radii: --r-*
//   - shadows, rings, filters, glass, backgrounds, masks: their tokens
//   - opacity: --opacity-*; transitions: --t-*; z-index above 0–3: --z-*
//   - breakpoints: only 640/720/860/1100 (CSS has no var() in @media)
//   - no custom properties defined outside tokens.css, no --ref-* outside it,
//     and every var(--name) must be defined (catches typos)
//
// @keyframes keep literal motion shapes (still color-checked). A line
// containing "token-exempt" (in a comment, with the reason) is skipped.
// See docs/design-tokens.md.
package designtokens
