package domain

import (
	"path/filepath"
	"strings"
)

// Photos from phone cameras are 12–50 MP and 3–12 MB; as base64 data URLs
// they would dominate every request (and the remote gateway's body limit).
// The vision model gains nothing past roughly 1600 px on the long side.
const (
	// MaxImageSide is the longest side an attached image is scaled to.
	MaxImageSide = 1600
	// MaxImageBytes is the largest original kept as-is (when it is also small enough).
	MaxImageBytes = 1_500_000
	// ImageJPEGQuality is the re-encode quality for photos.
	ImageJPEGQuality = 0.86
)

// ImagePlan says how to prepare one picked image for a message.
type ImagePlan struct {
	Reencode      bool
	Width, Height int    // target size when re-encoding
	MIME          string // target type when re-encoding
}

// PlanImage decides whether an image of w×h pixels, size bytes and the given
// MIME type is attached as-is or scaled down and re-encoded as JPEG.
// Animated-capable GIFs are kept (re-encoding would drop the animation);
// anything too big in pixels or bytes, or in a format browsers decode but the
// model may not (HEIC/AVIF/BMP/TIFF), is re-encoded.
func PlanImage(w, h int, size int64, mime string) ImagePlan {
	mime = strings.ToLower(strings.TrimSpace(mime))
	if mime == "image/gif" || w <= 0 || h <= 0 {
		return ImagePlan{}
	}
	keepable := mime == "image/jpeg" || mime == "image/png" || mime == "image/webp"
	if keepable && max(w, h) <= MaxImageSide && size <= MaxImageBytes {
		return ImagePlan{}
	}
	tw, th := w, h
	if long := max(w, h); long > MaxImageSide {
		scale := float64(MaxImageSide) / float64(long)
		tw, th = max(1, int(float64(w)*scale+0.5)), max(1, int(float64(h)*scale+0.5))
	}
	return ImagePlan{Reencode: true, Width: tw, Height: th, MIME: "image/jpeg"}
}

// ReencodedName gives a re-encoded image a matching .jpg name.
func ReencodedName(name string) string {
	base := strings.TrimSuffix(name, filepath.Ext(name))
	if strings.TrimSpace(base) == "" {
		base = "photo"
	}
	return base + ".jpg"
}
