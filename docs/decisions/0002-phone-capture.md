# 0002: Taking photos with the phone

Date: 2026-12-23. Status: accepted. Builds on 0001, which is still proposed.

## Goal

Scan an object from the phone: take photos, get the model back on the same phone. The
engine from 0001 stays on the computer.

## Options

| Approach | Gain | Cost |
|---|---|---|
| Web page served by the computer | works on Android and iPhone, nothing to install, no new dependency | the computer must be on and in the same network; no guidance while shooting |
| Android app | shows missing angles and blur while shooting, can lock lens and focus | a second code base in Kotlin, no iPhone |
| Copy the photos by hand | almost no code | the result does not come back to the phone by itself |

## Decision

The web page. `python -m phone3d.phone` prints a QR code; the phone opens the page, uploads
photos from its gallery, waits, and shows the model. An Android app can come later and use
the same server.

- **Photos come from the normal camera app**, not from a camera view in the page. Browsers
  open the camera to a page only over HTTPS, which a computer at home does not have without
  setting up certificates. The normal app also takes better photos. On iPhones, photos
  picked from the library have been reported to keep their camera settings, and photos taken
  from within the page to lose them; the focal length is needed.
- **JPEG only.** HEIC is refused, because the engine cannot read it.
- **The page shows what the engine makes**, a coloured surface with holes where no photo looked.
  It says that the size is unknown, because photos alone do not give it.

## Who can use the page

Everyone in the same network can reach the computer, so:

- The QR code holds a random key that is new on every start. Without it, nothing can be
  uploaded, started or downloaded.
- The server listens only on the address of the local network.
- Uploads must be JPEG and are limited in bytes, pixels and number. Files get names from the
  server, never from the phone.
- The connection is plain HTTP. Someone who can listen to the traffic of the network can see
  the photos and the key, so use it at home and not in a public Wi-Fi.

## What this changes in 0001

- Goal: the photos arrive from the phone, and the result is shown there.
- Step 5: the capture guide moves here. Automatic frame selection stays in 0001.
- Known limits: the computer must be on and in the same network as the phone.

0001 is not edited here, because it is still under review.

## Sources

- Camera access needs HTTPS: https://developer.mozilla.org/docs/Web/API/MediaDevices/getUserMedia
- Photo metadata on iPhones: https://bugs.webkit.org/show_bug.cgi?id=207088
