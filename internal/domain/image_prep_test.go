package domain

import "testing"

func TestPlanImage(t *testing.T) {
	cases := []struct {
		name     string
		w, h     int
		size     int64
		mime     string
		reencode bool
		tw, th   int
	}{
		{"phone photo", 4032, 3024, 4_800_000, "image/jpeg", true, 1600, 1200},
		{"portrait photo", 3024, 4032, 3_000_000, "image/jpeg", true, 1200, 1600},
		{"small jpeg kept", 1200, 900, 300_000, "image/jpeg", false, 0, 0},
		{"heavy but small dims", 1500, 1000, 2_400_000, "image/png", true, 1500, 1000},
		{"heic always", 800, 600, 100_000, "image/heic", true, 800, 600},
		{"gif kept", 3000, 3000, 9_000_000, "image/gif", false, 0, 0},
		{"unknown dims kept", 0, 0, 9_000_000, "image/jpeg", false, 0, 0},
	}
	for _, c := range cases {
		p := PlanImage(c.w, c.h, c.size, c.mime)
		if p.Reencode != c.reencode || (c.reencode && (p.Width != c.tw || p.Height != c.th || p.MIME != "image/jpeg")) {
			t.Errorf("%s: %+v", c.name, p)
		}
	}
	if ReencodedName("IMG_0042.HEIC") != "IMG_0042.jpg" || ReencodedName(".png") != "photo.jpg" {
		t.Error("ReencodedName")
	}
}
