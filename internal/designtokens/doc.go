// Package designtokens enforces the design-token rules for the web UI's CSS
// (gwc_assets/src). Its tests fail when feature CSS bypasses the tokens:
//
//   - colors: no hex/rgb()/hsl() or white/black; use semantic tokens, or
//     color-mix(in srgb, var(--token) N%, transparent) for a one-off alpha
//   - font-size / font-weight / the font shorthand: --text-* and --weight-*
//     (relative sizes such as em/rem/% are fine)
//   - border-radius: --r-* (0, %, inherit are fine)
//   - z-index above local stacking (0–3): --z-*
//   - reference tokens (--ref-*): only inside tokens.css
//   - every var(--name) must be defined somewhere (catches typos)
//
// A line containing "token-exempt" (in a comment, with the reason) is skipped.
// See docs/design-tokens.md.
package designtokens
