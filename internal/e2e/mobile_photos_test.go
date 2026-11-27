package e2e

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"strings"
	"testing"

	"github.com/mxschmitt/playwright-go"
)

func testPNG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{uint8(x * 255 / w), uint8(y * 255 / h), 160, 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// The phone can take a photo with the camera or pick from the library; big
// camera photos are scaled down on the phone before they travel.
func TestMobilePhotosFromCameraAndLibrary(t *testing.T) {
	s := NewMobileSession(t)
	p := s.Page
	PairMobile(t, s)
	click(t, p.Locator("#m-new-chat"), "new chat")
	waitVisible(t, p.Locator("#composer-input"), "composer")

	pick := func(item, wantInput string, files []playwright.InputFile) {
		t.Helper()
		click(t, p.Locator("#m-attach-trigger"), "attach menu")
		menu := p.Locator("#m-attach-menu")
		waitVisible(t, menu, "attach menu")
		box, err := menu.BoundingBox()
		if err != nil || box == nil || box.Y < 0 || box.Y+box.Height > 915 || box.X < 0 || box.X+box.Width > 412 {
			t.Fatalf("attach menu off screen: %+v (%v)", box, err)
		}
		chooser, err := p.ExpectFileChooser(func() error {
			return menu.GetByRole("menuitem", playwright.LocatorGetByRoleOptions{Name: item}).Click()
		})
		if err != nil {
			t.Fatalf("%s did not open a picker: %v", item, err)
		}
		id, _ := chooser.Element().GetAttribute("id")
		if id != wantInput {
			t.Fatalf("%s opened #%s, want #%s", item, id, wantInput)
		}
		if err := chooser.SetFiles(files); err != nil {
			t.Fatal(err)
		}
	}

	// Camera: the rear camera, one shot, scaled from 3000×2000 to 1600×1067 JPEG.
	if c, _ := p.Locator("#m-camera-picker").GetAttribute("capture"); c != "environment" {
		t.Fatalf("camera input capture=%q", c)
	}
	pick("Take photo", "m-camera-picker", []playwright.InputFile{{Name: "image.png", MimeType: "image/png", Buffer: testPNG(t, 3000, 2000)}})
	thumb := p.Locator(".m-attachments .att-chip.has-thumb .att-thumb").First()
	waitVisible(t, thumb, "photo thumbnail")
	info := evalString(t, p, `() => { const i = document.querySelector('.m-attachments .att-thumb');
		return i.naturalWidth + 'x' + i.naturalHeight + ' ' + i.src.slice(0, 15) + ' ' + i.closest('.att-chip').querySelector('.att-name').textContent; }`)
	if info != "1600x1067 data:image/jpeg image.jpg" {
		t.Fatalf("camera photo not scaled for the trip: %s", info)
	}

	// Library: several at once; small ones are kept as they are.
	small := testPNG(t, 320, 240)
	pick("Photo library", "m-photo-picker", []playwright.InputFile{
		{Name: "a.png", MimeType: "image/png", Buffer: small},
		{Name: "b.png", MimeType: "image/png", Buffer: small},
	})
	WaitUntil(t, 5e9, "three photos attached", func() bool {
		n, _ := p.Locator(".m-attachments .att-thumb").Count()
		return n == 3
	})
	if src := evalString(t, p, `() => document.querySelectorAll('.m-attachments .att-thumb')[1].src.slice(0, 14)`); src != "data:image/png" {
		t.Fatalf("a small photo was re-encoded: %s", src)
	}

	// Send: the photos go with the message and the composer clears.
	click(t, p.Locator("#m-send"), "send")
	WaitUntil(t, 5e9, "photos in the sent message", func() bool {
		n, _ := p.Locator(".msg-user img").Count()
		return n == 3
	})
	if n, _ := p.Locator(".m-attachments .att-chip").Count(); n != 0 {
		t.Fatal("composer kept the sent photos")
	}
	waitVisible(t, p.Locator(".msg-assistant .msg-actions"), "reply")
	for _, e := range append(s.ConsoleErrors(), s.PageErrors()...) {
		if !strings.Contains(e, "/gateway/") {
			t.Fatalf("runtime error: %s", e)
		}
	}
}
