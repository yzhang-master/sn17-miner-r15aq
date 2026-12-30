PLAIN = ''
STRICT = """

A strict evaluator will see the photo and the module from each of these four cameras and answer one question: which model is the more faithful 3D reproduction of the reference? 0 is a perfect match, 3 is slight shape differences or missing small details, 5 is wrong style or significant details missing. For each of the four close-ups name the one thing that would make this evaluator prefer another model, and correct those four things in this reply."""
MATERIALS = " Give every material that shows a surface pattern, print, grain, weave or label in the photo a colour map that reproduces it: a small DataTexture drawn in code on the right face, with UVs on that geometry. Keep a flat color only where the photo shows a plain surface. Set each material's metalness and roughness from the photo: keep metal where a part looks metallic and gloss where it shines, and make a part matte only where the photo shows a matte surface."
EDIT = """Improve the current module so it matches the target more closely. Every visible difference costs points.
The images above are the target, then the current module close up from the judge's four front cameras in this order:
30 degrees left, 30 degrees right, from slightly below, from above. Each close-up shows the module at the judge's
resolution, so judge its fine detail from these. The last image is the judge's second-stage grid: bright neutral light on
gray, with views around the object.

Compare them with the target and fix what differs, in this order:
1. Pose: how the whole object stands, turns and leans is settled, and it is that of the target: leave it as it is. Where a
   single part points another way than in the target, correct that part.
2. Proportions: the overall width : height : depth, then the size and position of each part. Correct proportions in
   the parts' own sizes and positions, never by scaling the whole object or a group that holds it.
3. Signature details: what a viewer would name first about this object (exact text letter by letter, rows of stones,
   chain links, foot caps, seat colors, zippers, mesh, handles). Count every repeated part.
4. Colors and materials in the bright views: hue, saturation, depth of tone, gloss, transparency.
5. The grid: every part must stay recognizable and keep its color. Keep the depth of each color and the metalness
   the target shows: a part that looks dark in the grid is no reason to lighten it or to make it less metallic.
   Complete any back or side that is missing, flat or hollow.

Ignore differences caused only by the plain background or the lights. Keep everything that already matches; do not
simplify or drop correct detail. Make each change large enough to be visible in the renders.{focus}

Reply format for this step only: first the differences you found, most damaging first (at most 12 short bullets, no
code), then edits to the current module, not a new module, as one or more blocks:
<<<<<<< LINES 120-134
(how line 120 starts, at most 30 characters)
(how line 134 starts, at most 30 characters)
=======
(the lines that replace lines 120 to 134)
>>>>>>> REPLACE
Every line of the current module below starts with its number and a bar. The numbers are not part of the code: leave them
out of the replacement lines. Both numbers are included in the range, and they always mean the module as printed here,
whatever the other blocks do. For a single line write LINES 120 and one quoted start. Ranges must not overlap. Do not
copy the old lines beyond the quoted starts. An empty replacement deletes the lines. To add code after line 120, replace
line 120 with itself followed by the new lines. Keep the ranges tight: one block for each place that changes.
If most of the module has to change
(for example the overall proportions), return the complete module in exactly one ```javascript fenced
code block instead of blocks.

Current module:
{source}"""
JUDGING = """## How the asset is judged

- Your module is wrapped automatically: the returned object is centered and uniformly scaled to fill the
  [-0.5, 0.5] cube. Build at any convenient natural scale; do not add your own fitting code.
- First stage, deciding most comparisons: a VLM judge compares four views by cameras on the +Z side with the target, on
  a white background in bright neutral light: 30 degrees left of +Z, 30 degrees right of +Z, straight on from slightly
  below, and straight on from 30 degrees above. Penalties: 3 = minor shape differences or missing small details,
  5 = wrong style or significant details missing, 7 = related but wrong object, 10 = wrong object.
- Second stage, deciding close comparisons: the judge rates a 2x2 grid of views around the object (front-right, back
  right, back left, front-left, from slightly above) on a mid-gray background in the same bright neutral light. It
  checks color and material accuracy, missing details, and a checklist of countable features, so every part must stay
  recognizable and keep its color there too.
- A missing, flat, hollow or paper-thin back or side loses, unless the photo shows that side open. Floors, walls,
  backdrops, pedestals or boxes that the photo does not show count as artifacts. Near-white thin geometry is checked
  against a gray background.

## Pose

Y is up and the object keeps its real orientation: it stands on its base as it does in reality. Turn it about the Y
axis so the side the photo shows faces +Z, with the same left-right direction. Keep a lean or diagonal only when the
object itself lies, leans or runs diagonally in the photo; never tilt or rotate the whole object to copy the photo's
camera angle, because the judge's cameras are fixed.
- A long object shown from the side (car, boat, train, shoe, knife, animal in profile) runs along X, not toward the
  camera.
- A thin flat object shown face-on (plate, tray, clock, sign, coin, book cover) turns that face toward +Z.
- An object whose height is under half its width or depth leans forward afterwards by about the angle the photo looks
  down at (38 degrees at most, a long thin one less). Do not add or correct that lean.
- Scale only uniformly: set each part's proportions in its own geometry, never with a non-uniform scale on the whole
  object or on a group that holds the whole object."""
GUIDANCE = """## How to build it

- Reconstruct the whole model the photo shows: the main object and everything built with it, such as a base plate,
  ground tile, terrain, floor or walls (dioramas, cut-away rooms, figures on bases) and the other objects on it. Ignore
  only the studio background, its soft shadow and reflections.
- Match the silhouette and proportions first (estimate each part relative to the largest dimension), then
  reproduce counts of repeated features exactly (legs, spokes, ribs, buttons, numerals, windows...).
- Be thorough: a complete module is usually 6,000 to 8,000 tokens of code. Spend that on what the photo shows: every
  distinct part, accurate profiles, bevels, rims, seams, handles, holes, feet, and printed patterns or labels (a small
  DataTexture on the right face). Use helper functions and loops, so the length goes into detail and not repetition.
- Copy the details a viewer would name first: visible text and logos letter by letter, rows of stones, chain links,
  foot caps, zippers, mesh and weave, and the colors of parts seen through windows.
- Match colors from the image as hex values, keeping their hue and saturation; do not wash them out. Between two
  shades, take the deeper one in the bright light, but avoid near-black: use at least about #2a2a2a for black parts.
- Metals: metalness about 0.5-0.6, low roughness and a light base color (silver around #c0c0c0, gold around #d4a64a).
  Silver at metalness 1.0 is about a tenth darker than at 0.6.
- Glass and clear plastic: transparent: true with opacity 0.35-0.6, a visible tint and visible rims, so the object
  stays visible on a white background.
- Use smooth, well-tessellated forms for organic shapes (LatheGeometry profiles, scaled spheres, CapsuleGeometry,
  TubeGeometry along CatmullRomCurve3, ExtrudeGeometry with bevels) and crisp primitives for hard surfaces. Lathe and
  Shape points are THREE.Vector2; tube paths use THREE.Vector3.
- Openings (cups, bowls, pots, tubes) need real wall thickness: a lathe profile that walks up the outside, across the
  rim and back down the inside, or Shape holes for extrusions. A dark patch is not a hole.
- Thin parts (wires, rods, frames, straps) need a visible thickness of at least about 1% of the object's size.
- Wheels turn with their axle: on a vehicle shown from the side (axles along Z), tori keep their default orientation
  and cylinders need rotation.x = Math.PI / 2; on a vehicle facing +Z (axles along X), tori need
  rotation.y = Math.PI / 2 and cylinders rotation.z = Math.PI / 2.
- Slow scenes time out. Stay under about 60,000 vertices, 120 draw calls and 5,000 instances; share geometries and
  materials, use InstancedMesh for repeats, and keep each DataTexture at most 512x512. Per-pixel texture loops stay
  cheap: use at most 256x256 when each pixel does more than a few operations, no Math.exp or Math.pow and no nested
  blending loops per pixel, and precompute curves and noise into small tables. Geometry with a map needs UVs.
- Never put a unary minus or plus directly before ** (-x ** 2 is a syntax error); write -(x ** 2).
- Fully deterministic code only."""
SLANT = """- A long thin object that itself runs diagonally across the photo (a utensil, tool, rod, tube or handheld device)
  keeps the slant the photo shows. Build it along X as above, then turn the whole object about the Z axis by the
  angle its long axis makes with the horizontal in the photo, so the end that is higher in the photo is higher in
  the model too, on the same side. Do not slant an object the photo shows level or upright.
"""
FO_OLD = """- An object whose height is under half its width or depth leans forward afterwards by about the angle the photo looks
  down at (38 degrees at most, a long thin one less). Do not add or correct that lean."""
FINER = (
    ('(judges see fine surface detail: give every visible material the surface the photo shows):',
     '(judges see fine surface detail: give every visible material its real surface, as the photo suggests it):'),
    ('Where real parts meet or fold in, less light arrives (ambient occlusion); without it joints look flat, so an object or scene of many parts,\nlayers or folds ends with',
     'An object or scene of many parts, layers or folds ends with'),
    ('its own joints, folds and undersides get depth.',
     'a soft shade where its own\nparts meet. It adds no detail: seams, grooves, rims, trims and fasteners that the photo shows are built as geometry or drawn in a color map.'),
    ('(about 1,800 vertices): use 8-16 for small or repeated pieces or a faceted look.',
     '(about 1,800 vertices); use 8-16 only for pieces that repeat many times or for facets that the photo shows.'),
    ('Look at the render: if joints look\n  flatter than in the photo, raise it; if colors look dirty or whole faces turn gray, lower it.',
     'In an edit leave both numbers as\n  they are; lower them only when colors look dirty or whole faces turn gray. Where a part looks flatter than in the photo, build its\n  missing pieces, seams or relief instead of more shade.'),
    ('default 16, 6-8 for thin rods and ropes; add it yourself.',
     'default 16; use 6-8 only for rods and ropes that repeat many times. Add it yourself.'),
)
NEVER_DROP = 'never drop text that another version had.'
LETTERS = " Draw each item in Latin letters, digits and common signs with the library's built-in font (other scripts by hand, as the photo shows them): `F.label` as the material map of the part that carries it, or `F.text` inside that part's `F.paint` texture (`F.paint(512, ...)` for long or small text; one 512 texture uses a quarter of the 4 MB texture memory), large enough to read in the four close-ups."
LETTERING_NOTES = """The library's lettering: inside an `F.paint` callback, `F.text(set, text, x, y, dot, hex, {spacing, bold})` writes legible letters with a built-in 5x8 font (A-Z, a-z, 0-9, common signs; `dot` = pixels per font dot; returns the width); `F.textWidth(text, dot)` measures. `F.label(text or [lines], {size, bg, color, dot, align})` -> a DataTexture with the text centered (size 256, 512 by itself for long text), for `F.mat(0xffffff, {map})`. Never write your own font for these letters. The font has Latin letters, digits and common signs only: draw text in any other script (Cyrillic, Greek, Chinese, Japanese, Korean, Arabic and others) with your own per-pixel strokes in that part's `F.paint` callback, shaped as the photo shows it. Texture memory stays within 4 MB: the textures that carry this text come first, then fewer textured kinds (0.5 MB each at the default size 256), `size: 128` for small parts.
"""
