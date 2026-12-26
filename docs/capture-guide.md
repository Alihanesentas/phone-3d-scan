# How to film an object

The scan is only as good as the photos. Every point of the object has to be sharp in at
least three photos taken from different places.

## Before you start

- **Object**: something with texture, such as wood, stone, fabric or print. Shiny,
  transparent and plain single-colour surfaces fail. It must not move or change shape.
- **Table**: put it on something with a busy pattern, for example a newspaper. The pattern
  helps to find the camera positions. Do not use a mirror or a glass table. A pattern
  that repeats, such as a checked tablecloth, does harm: it looks the same in many places.
- **Light**: bright and soft, from all sides. A cloudy day or a lit room is good. Direct
  sun, a flash and your own moving shadow are bad.
- **Space**: leave room to walk around the object. If there is none, put the camera on a
  tripod and turn the object together with a patterned plate or newspaper under it. Do not
  touch the camera meanwhile: the program recognises the background by its standing still.
  Walking is better, because the light then stays the same on every side of the object.

## Camera

- Use the main camera (1x) for the whole scan and do not zoom. Many phones switch to
  another lens when you get close; turn macro mode off or keep a little more distance.
- Lock focus and exposure on the object (on most phones: hold your finger on it).
- Video: a short exposure matters more than resolution. Turn off strong stabilisation if
  the phone lets you, because it bends the picture.

## The walk

1. Keep the object in the middle, filling half to two thirds of the picture.
2. Walk one slow full circle at a low height, looking slightly down. Take 40 to 60 seconds.
3. Do a second circle higher up, looking down at about 45°.
4. End each circle where it began, so that the last pictures overlap with the first.

If you take single photos instead: one every 10°, so about 36 for each circle. On the
synthetic test scene matching was reliable up to 30° between photos and mostly failed at 50°.

Do not stand still and turn the camera. Only a change of position gives depth.

## Pick the frames

```sh
uv run phone3d frames walk.mov out/scan      # or a folder with photos
```

This chooses sharp frames with enough overlap, writes them to `out/scan/images` and lists
the places to film again: blurred stretches and jumps where neighbouring frames no longer
overlap.

A scan has no absolute size. Put something of known length, such as a ruler, next to the
object if you need real measurements.
