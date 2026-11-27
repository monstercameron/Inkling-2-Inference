// Package inklingserver embeds the entire inkling_server Python package into
// the Go binary so Inkling Studio executables can host the FastAPI/CUDA backend
// in-process without requiring loose .py source files on disk.
package inklingserver

import "embed"

// Sources holds all Python source files of the inkling_server package.
//
//go:embed *.py
var Sources embed.FS
