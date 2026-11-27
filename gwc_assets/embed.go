// Package gwcassets embeds the compiled GoWebComponents v8 frontend bundle
// and Inkling Studio application icons for both the web server and the native
// Windows desktop + system tray executable.
package gwcassets

import "embed"

// Dist holds the compiled GWC WebAssembly frontend bundle (index.html, app.css,
// bootstrap.js, wasm_exec.js, app.wasm, and icon assets).
//
//go:embed all:dist
var Dist embed.FS
