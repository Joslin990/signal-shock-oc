# Signal Shock – custom CGI clone trooper (Gmod)

Base: Jajoff's CGI 501st trooper (workshop 2827780281 – must stay subscribed; the
model borrows its animations and shared textures).

## Install
1. Subscribe to Jajoff's CGI 501st Legion pack on the Workshop (id 2827780281).
2. Copy (or junction-link) `addon/` into `garrysmod/addons/` as `signal_shock`.
3. Restart Gmod → Playermodel menu → **Signal Shock**. The gear bodygroups (vest, packs, headwear, ...) are in the
   playermodel's bodygroup sliders.

Only `addon/` is the Gmod addon; everything else (`tools/`, `textures/`, `showcase_addon/`, ...) is the build pipeline.

## Server (from GitHub)
Gmod needs `addon.json`, `lua/`, `models/`, `materials/` at the root of `garrysmod/addons/<name>/`, but main's root is
the build pipeline (the addon is in `addon/`), so a clone of main shows the model as an ERROR. The GitHub Action
`.github/workflows/gmod-addon-branch.yml` keeps the branch **`gmod-addon`** = the contents of `addon/` at the root,
updated on every push to main that touches `addon/`. On the server:
`git clone -b gmod-addon https://github.com/Joslin990/signal-shock-oc.git garrysmod/addons/signal_shock`
(update: `git pull` in that folder; or point the host panel's git addon installer at branch `gmod-addon`).
The server also needs Jajoff's pack (workshop 2827780281): add it to the server's Workshop collection
(`+host_workshop_collection`).
Players: `lua/autorun/server/signalshock_resources.lua` makes them download Jajoff's pack from the Workshop, and this
addon from the Workshop once `SIGNALSHOCK_WORKSHOP_ID` is filled in; until then it offers the model/material files as
direct downloads from the server (needs `sv_allowdownload 1`; set up FastDL with `sv_downloadurl` or it's slow, ~75 MB).
FastDL: the files must also be on the FastDL web host, bz2-compressed, at the same paths. Build the bundle with
`python tools/build_fastdl.py`: `workshop/signalshock_fastdl.zip` holds
`models/signalshock/*.bz2` and `materials/signalshock/**/*.bz2` (27.7 MB); extract it into the root that
`sv_downloadurl` points at, so e.g. `<sv_downloadurl>/models/signalshock/signalshock.mdl.bz2` exists. Re-upload after
every model/texture change (a stale FastDL copy that doesn't match the server's file makes players see ERROR).

## Server package (manual install)
For a server admin who copies files instead of using git: `python tools/build_server_zip.py` builds
`workshop/signal_shock_server.zip` = `signal_shock/` (the addon, minus `addon.json`'s ignore patterns) + `INSTALL.txt`
(install steps, the DarkRP job line, the bodygroup list; the text is `SERVER_INSTALL` in the script). Send it with
`workshop/signalshock_fastdl.zip` if the server uses FastDL. Rebuild both after every change to `addon/`.

## Local DarkRP test (`darkrp_test_addon/`, never on the server)
Link it into `garrysmod/addons/` next to `addon/`. It adds a "Signal Shock (test)" DarkRP job (the spawn job), applies
the C menu Playermodel bodygroups/skin to the player (DarkRP's job models ignore them; stands in for the server's
bodygroup menu), and runs a self-test 12 s after joining (console `ss_selftest`, results in `data/ss_selftest.txt`).
Gmod checks `+gamemode darkrp` before it mounts Workshop items, so a subscribed DarkRP isn't found at launch: extract its
.gma with `gmad.exe extract` into a folder linked into `addons/`, then launch with `-condebug +gamemode darkrp +maxplayers 1 +map gm_construct`.

## Workshop
For players' downloads (see above). Steam must be running for gmpublish.
- Build: `"<GarrysMod>/bin/gmad.exe" create -folder "d:/signal shock oc/addon" -out "d:/signal shock oc/workshop/signal_shock.gma"`
- First upload: `"<GarrysMod>/bin/gmpublish.exe" create -addon "d:/signal shock oc/workshop/signal_shock.gma" -icon "d:/signal shock oc/workshop/thumbnail.jpg"`
  (prints the new item's id; the thumbnail must be a 512x512 JPG). Then put the id in `SIGNALSHOCK_WORKSHOP_ID`,
  rebuild, and update.
- Update: `"<GarrysMod>/bin/gmpublish.exe" update -addon "d:/signal shock oc/workshop/signal_shock.gma" -id <id> -changes "..."`

## Layout
- `addon/` – the Gmod addon (junction-linked as `garrysmod/addons/signal_shock`)
  - `models/signalshock/signalshock.mdl` – copy of `trooper.mdl`, materials redirected to `materials/signalshock/`
  - `materials/signalshock/` – VMTs; `armor`, `helmet`, `pauldron` use local VTFs
  - `lua/autorun/signalshock_pm.lua` – registers the "Signal Shock" playermodel
- `textures/*.png` – **paint these** (`textures/original/` = untouched reference)
- `tools/build_textures.py` – converts the PNGs to VTF
- `_source_501st/` – extracted 501st pack (reference only)

## Design
- Body: war-torn white armor with a blood-splatter red pattern (after the reference image of the trooper in the
  red-splattered armour), by `tools/paint_body.py` (`PATTERN = "splatter"`; rebuild:
  `python tools/paint_body.py && python tools/build_textures.py`, ~3 min). A solid red stripe runs straight down the
  middle of each knee plate (`knee_stripe_mask`, `KNEE_STRIPE_W`), and both shoulder caps (the plates the arm patch and
  the Coruscant decal sit on) are solid red (`shoulder_cap_mask`); white skin only: paint_body also writes
  `textures/masks/armor_unstriped.png`, which make_dark_skin darkens instead). Painted from each texel's 3D position (armour
  baked in UV space), so drips run down the model and shapes cross UV seams: solid red boots (`BOOT_Z`), red rising up the
  shins densest at the ankle (`SHIN_Z`), red cuffs at the wrists thinning up the forearms (`WRIST_T`), and elsewhere
  blood splats (ragged core, tapering spikes, tip droplets, drips, satellites; `SPLAT_N`), vertical drip streaks and thin
  branching claw streaks (`VEIN_COVER`) at `BASE_DENSITY`. Splatter only lands on the white plates; the solid parts cover
  whole boot/shin/cuff pieces. Red colours are taken from the finished helmet's red paint (re-run after changing the
  helmet). Weathering on top = chips, scorch marks, grime; the crack network is off (`CRACK_STRENGTH = 0`, 0.62 brings it back) (constants at the top;
  `python tools/paint_body.py <seed>` for a new layout). `PATTERN = "markings"` restores the old stock CG red markings
  (red where `textures/original/cg_armor.png` is red, mostly-red UV islands filled).
- Helmet: the reference image (`textures/reference/helmet_ref.png`) is projected onto the model:
  `tools/project_ref.py` (camera fit from landmarks + outline, direct + mirrored pass), then
  `tools/compose_helmet.py` (brightness match, fill for the back from `paint_helmet.back_fill`).
  Rebuild: `python tools/project_ref.py 1e9 && python tools/compose_helmet.py && python tools/build_textures.py`
  (current texture uses the tighter fit: `python tools/project_aligned.py && python tools/compose_helmet.py && python tools/build_textures.py`)
- Bare head (helmet bodygroup 1 = `head_clone`, material `face`; hair bodygroup 0 = bald, 1-6 = styles, material `hair`):
  `tools/paint_head.py` paints `textures/face.png` (2048, upscaled from the stock 1024) and `textures/hair.png` from
  `textures/original/face.png`/`hair.png` (extracted from Jajoff's cgishared DXT5 VTFs on first run, `vtflib.read_vtf_any`).
  Black buzz cut on the scalp (`HAIRLINE` = hairline height by azimuth round the head, so the bald option has black hair
  too); every hair style black (the stock grey strands darkened where the texture's alpha marked the tint, and hair.vmt's
  player-colour tint removed, so player colour no longer changes it); tattoo "0312" in blue-black ink on the forehead
  above the wearer's left eye (`TATTOO_*`, front-projected from each texel's 3D position).
  Rebuild: `python tools/paint_head.py && python tools/build_textures.py`. face.vmt/hair.vmt point at `signalshock/face`/`hair`.
- Commander's visor (body bodygroup "helmet attachments I" = 1, Jajoff's `visor.smd`, the plate over the brow):
  `tools/paint_visor.py` paints `textures/visor.png` with the helmet's own paint projected onto it (front-facing texels
  from straight in front, the rest radially from the helmet's centre), so the skull stays in place and the white/red
  splatter runs straight across it; the stock texture's bevel/underside shading is kept faintly, its trim stripes are
  dropped. visor.vmt points at `signalshock/visor` (same material settings as helmet.vmt).
  The stock visor's normals are reversed (in game it only caught the bluish sky ambient, never the sun):
  `tools/fix_visor_normals.py` flips them in the .vvd (safe to re-run; run it again after `reshape_helmet.py write`).
  Rebuild: `python tools/paint_visor.py && python tools/build_textures.py` (re-run after changing the helmet texture).
- Sun visor (Jajoff's `shade.smd`, the band over the eyes): the body's "headwear" option 1 mesh, so with the helmet on,
  headwear 1 = sun visor (with the helmet off the same option is the patrol cap, and the lua hides the shade through its
  sub-material). Painted by `tools/paint_visor.py` the same way as the commander's visor (`textures/shade.png`, part
  "shade"; the stock texture is black, so none of its shading is used). shade.vmt points at `signalshock/shade`; its
  normals are fine as they are.
- Geometry: `tools/reshape_helmet.py write` (rebuilds from `_backup_model/`; then re-run `fix_visor_normals.py`) lowers the visor top under
  the skull's jaw and removes the raised crest strip on top of the dome; `compose_helmet.fill_crest` paints
  over the reference's crest stripe where the strip used to be. The stock belt (with its box pouches) is removed from the body
  (`REMOVE_BELT = True`; its band is kept, stretched to close the waist and painted plain white), and drawn by the ARC model
  instead, so it is only worn with the ARC gear and disappears under the tactical kit's plate carrier (see ARC equipment).
  paint_body.py paints from the original mesh in `_backup_model/`, so the belt's texels are painted at their real positions.

- ARC equipment (the default loadout, after the reference screenshot of the red ARC trooper): Jajoff's ARC trooper copied as
  `models/signalshock/signalshock_arc.mdl` by `tools/setup_arc.py` (materials in `materials/signalshock/arc/`; its
  body/helmet/head VMTs are `$no_draw`, so only the gear draws) and bonemerged by `signalshock_gear.lua`: kama, gauntlets
  (indicator lights on the left), shin guards, chest plate, pauldrons + collar, ammo pauldron (right chest), ARC
  backpack (its pistol holsters, bodygroups "gunpouch R"/"gunpouch L", are switched to blank by the lua). `tools/paint_arc.py` repaints `textures/arc/*.png` from the stock ARC textures: grey plates ->
  the body's white, 501st blue -> the helmet's red (kama trim darker, `KAMA_TRIM`), wearer's right pauldron white / left
  red, blood splatter like the body (`SPLATTER`; on red paint as darker dried blood), the body's weathering. Chest plate:
  red double-line design down to the belt (`LINES`, `WEDGES`, mirrored), the red Galactic Republic cog beside the ammo
  pauldron (`EMBLEM`; sampled from `textures/reference/emblem_republic_cog.jpg` by `republic_cog()`), fine blood specks
  only (`CHEST_SPECKS`). Belt: the ARC model's own "armor" mesh is cut down to the stock belt (pouches, back plate;
  `setup_arc.belt_only` collapses the rest in its .vvd) and drawn with our `signalshock/armor` texture. Rebuild:
  `python tools/paint_arc.py && python tools/build_textures.py` (~4 min; re-run after changing the helmet or armor texture).
  Crossed kama straps + thigh pouches (after the user's reference, `textures/reference/kama_pouches_ref.jpg`): two black
  webbing straps in a wide, shallow X just under the belt (each from under the belt beside the buckle down to the top
  of a pouch on the opposite thigh, a metal buckle near the top), and a two-tier box pouch hanging on each
  thigh over the kama, painted the armour's red (`gear_red_paint`; the gear's skin 1 swaps it back to black) (flapped upper box with two ridges on a bigger lower box; `kama_pouch`, `KAMA_POUCH_*`). Pouches and straps are
  rigged mostly to the pelvis (`KAMA_POUCH_THIGH` = share following the thigh, rig type "mix"), so the two pouches hang
  level in any stance; fully on the thighs they sat at different heights, gear bodygroup
  `kamastraps` (`build_kama_straps` in build_gear.py: pulled taut over the ARC kama + hips;
  `KAMA_STRAP_*`), shown by the lua only with the ARC gear. Rebuild: `python tools/gear/build_gear.py`.
  Loadout selector: the body's "loadout" bodygroup (Jajoff's "chest attachments I", renamed by `patch_bodygroups.py`;
  its own meshes repointed to the `helmet_plate` skin slot, which is `$no_draw`): 0 = ARC gear, 1 = tactical kit (the
  gear model below), 2 = tactical kit without the vest, 3 = tactical kit with only the vest (no belt, holster, thigh
  pouch), 4 = none. With the ARC gear the kit is blanked. The "backpack" selector works with every
  loadout (see Pack choice below). Pre-patch model: `_backup_model/signalshock.pre_loadout.mdl`.
  Never hide `gunpouches`/`guns`/`ammo`/`armor_gunner` with `$no_draw`: Jajoff's "gunpouch R/L", "chest" 3 and
  "chest attachments II" options share them and would show nothing in bodygroup menus. `patch_bodygroups.py` also gives
  every option a readable name (`LABELS`; menus label options by submodel name, and blank ones show empty or not at
  all). Model before that: `_backup_model/signalshock.pre_bglabels.mdl`.
  Extras selector: `python tools/add_gear_selectors.py` (after `setup_addon.py` and `patch_bodygroups.py`) appends one
  bodygroup to the body model whose options are all blank, so server bodygroupers (Closetter) and the Playermodel menu
  can turn off the small gear pieces: "extras" 0 = all, 1 = no shoulder patches, 2 = no wrist computer, 3 = no kama
  straps, 4 = none (the lua maps them in `EXTRAS`). Each piece still shows only with its loadout. It used to be seven
  on/off groups (vest, belt, holster, thigh pouch, patch, kama straps, wrist computer); condensed to keep the menus short:
  the kit's big pieces moved into the loadout options. The bodypart is appended to the .mdl and all three .vtx files with
  no meshes, so the mesh tables are unchanged. To change it, start from `_backup_model/signalshock.pre_gearselect.*`
  (copy over the model files, run `patch_bodygroups.py`, then `add_gear_selectors.py`).
- `helmet_preview.png` / `helmet_vs_reference.png` – checks of the current helmet.
- `preview.png` – software render of the built textures.

- Skins: 0 = white (above), 1 = black: `tools/make_dark_skin.py` makes a `*_dark` copy of every painted texture
  (body armor/helmet/pauldron/visor/shade, ARC armor_arc/pauldron/cama/gunpouches) from the finished one: white paint ->
  black (`BLACK`), red paint -> darker grey (`GREY`), the rest unchanged, so the design matches exactly; the visor lens
  gets `hvisor_dark` (red, `$selfillum`, an even backlit glow across the lens, hottest along the eye slit, `LENS`/`LENS_HOT`; overlaid with a glowing hex grid from `textures/reference/lens_hex.png`: dimmed cells, hot lines, `HEX_CROP`/`HEX_CELL`/`HEX_LINE_HOT`, 2048px so the lines stay sharp). Matching `*_dark.vmt`s; skin family 1 of signalshock.mdl and signalshock_arc.mdl
  maps each material to its dark one (Jajoff's helmet2/helmet3 families replaced; texture array + skin table appended
  at the end of the .mdl). `signalshock_gear.lua` gives the ARC model the wearer's skin and, with skin 1 and the helmet
  on, adds a small red light behind the lenses, inside the helmet, centred on the eye slit, shining out through the
  visor (it doesn't light the helmet's outside; no sprite) (`GLOW_FWD`, `GLOW_UP`, `GLOW_*`; console `signalshock_visorglow 0|1`). The tactical
  kit has no dark version (it is black). Rebuild after repainting, and after `setup_arc.py`:
  `python tools/make_dark_skin.py && python tools/build_textures.py`. Pre-skin models: `_backup_model/*.pre_darkskin.mdl`.

- Tactical gear: separate model `models/signalshock/signalshock_gear.mdl`, built by `tools/gear/build_gear.py`
  (procedural meshes fitted to the body + rigged to its skeleton, textures from `tools/gear/gear_textures.py`,
  compiled with Gmod's studiomdl). `lua/autorun/client/signalshock_gear.lua` bonemerges it onto anyone wearing
  the Signal Shock model. Bodygroups: belt, vest, holster, thighpouch, backpack (rucksack / assault pack / blank), patch.
  Pack choice: the player model's own "backpack" bodygroup (Jajoff's packs: hidden via `$no_draw` in their four VMTs and
  the options renamed by `python tools/patch_bodygroups.py`; re-run it after `setup_addon.py`) picks the pack in the
  lua (`PACK_*`), with every loadout, so bodygroup menus pick it: 0 = standard pack (ARC gear: ARC backpack, tactical
  kit: rucksack, no loadout: none), 1 = rucksack, 2 = assault pack, 3 = ARC backpack (with another loadout the ARC model
  shows only its backpack: every other ARC bodygroup set to its blank option, which Gmod names "empty"), 4 = none. Never change
  the body model's structure (mesh/model counts): meshes carry global ids and Gmod crashes on load. Pre-patch copy:
  `_backup_model/signalshock.pre_bodygroups.mdl`. Second pack: `build_assault_pack` (rounded clamshell, admin pocket over
  a MOLLE front pocket, side compression straps).
  Rebuild: `python tools/gear/build_gear.py` (re-run after `reshape_helmet.py write`).
  Drop-leg hangers (`hanger`): each runs up the battle belt between its pouches and tucks under the carrier's cummerbund
  (ends hidden there), and from the belt's bottom edge runs taut over the hip (`taut_path`, upper hull of
  the current pelvis/thigh surface) to the platform, with a ladder-lock buckle and its free end; holster = two straps in a V,
  thigh pouch = one. Skinned with a smooth pelvis->thigh fade (nearest-vertex weights kinked them when posed).
  Fit: straps/bands under tension rest on the convex hull of what's under them (`RadialMap.wrapped`, `sagittal_strap`),
  so they bridge dents instead of hugging every contour. The front plate bag is contoured flush to the chest (`Plate(contour=3.0)`: chest depth map closed with a 3u ball, +0.22 clearance);
  bags are stuffed `pillow()` panels. The cummerbund runs taut from under the front plate bag to
  under the back one. The pack is a field rucksack (domed top lid + lid straps, MOLLE rows across the upper front, big flapped
  front pocket with two closure straps, puffy sustainment pouches on both sides, bottom compression strap); its back panel
  rests on the back plate bag (rear depth map, semi-rigid), with padded
  shoulder straps on the trapezius, lower adjuster straps into the bag's side seams, and a sternum strap.
  The pack harness (shoulder straps, adjusters, sternum strap) is currently off: `PACK_HARNESS = False` in build_gear.py.
  The pack's shoulder straps use `curved_strap`: the taut-hull fit is solved in a space sheared along a centreline whose
  x varies round the shoulder (`strap_x` in `build_backpack`: close-set V out of the pack top, over the trapezius, S-curve
  out toward the armpit), and the pad is tilted sideways to the surface under it.
  The back plate follows the back's vertical profile (`Plate(follow=R)`) because the armour's thick upper-back
  shell would leave a rigid panel hanging off the lower back; the battle belt wraps the current waist's hull.
  Check the fit in the in-game idle pose: `python tools/gear/pose_preview.py out.png` (skins body + gear with the
  bone dump `preview_addon` writes to `data/ss_preview/bones_idle.txt`; also writes `_sec`/`_sag` cross-sections).
  Previous version: `_backup_gear/`. Preview without Gmod:
  `python tools/gear/preview_gear.py out.png`.
  Colour: all gear fabric is black nylon (`SCHEME = "black"` in gear_textures.py: gear_ocp/gear_ocp_molle/gear_camo/
  gear_molle become black, a shade lighter than the webbing/hardware, full-strength MOLLE row shading). `SCHEME = "camo"`
  restores the red OCP camo described next.
  Camo: all gear (belt, plate carrier, holster, thigh pouch, backpack) uses an OCP-layout camo recoloured to body red
  (read from helmet.png), a lighter red and black (`gear_ocp`, `gear_ocp_molle`; the MOLLE rows are shaded at 35% strength,
  full strength cuts the high-contrast blobs into blocks). The old multicam-style `gear_camo`/`gear_molle` are still
  generated but unused.
  Name tapes on the plate carrier's upper chest, above the admin pouch: black with white block lettering, RASCAL on the
  wearer's right, G.A.R. on the left (`TAPES` in gear_textures.py -> `gear_tape_*` textures; placed in `vest_parts`,
  fitted to the bag's sloping surface so the text isn't stretched; rigid to the front bag's anchor so they move
  with it when breathing).
  Grenades (`grenade_hang`: thermal-detonator ball, fuze, pull ring) are clipped to MOLLE by their spoons, as really carried:
  upright in front of the row, the spoon a near-straight lever from the fuze angling down the body's inner side,
  behind the webbing, free end kicked out below the row. One each side of the plate carrier's cummerbund just behind
  the front plate, two on the rucksack's MOLLE (2nd row) outside the lid straps, two on the assault pack's pocket.
  Each hangs from its own jigglebone (`Body.add_jiggle_bone`, pivot at the row, +X toward the grenade;
  `$jigglebone ... is_flexible`, settings in `JIGGLE_QC`) so they sway when walking/running.
  Showcase: `ss_anim walk` / `ss_anim run` plays the cycle in place to watch it.
  Thermal-detonator ball (`thermal_detonator`): lat/long UV sphere in brushed silver with seam rings, staggered meridian
  seams, pole caps, fasteners, scratches and soot (`gear_thermal`, texture seam toward the bag), a raised ribbed equator
  band (`gear_thermal_band`) and a control panel on the band facing out (arming slider, buttons, red indicator lights that
  glow: `gear_thermal_panel` is RGBA with the glow mask in alpha, `$selfillum`; see `SELFILLUM` in gear_textures.py).
  Unit patch "THIS WE'LL DEFEND" on both packs (`pack_patch`, `gear_patch_twd`, alpha-tested; `gear_textures.patch_twd`:
  `textures/reference/patch_this_well_defend.png` with its black background cut out): on the rucksack's front pocket
  flap between the closure straps (`PACK_PATCH_W_RUCK`), on the assault pack's MOLLE pocket face between the grenades
  (`PACK_PATCH_W`), projected onto the pocket face only and lifted clear of the straps / MOLLE tacks.
  IFAK (`ifak`: padded pouch, zip round the face, two pull tabs, webbing rip-away handle) in the top middle of each
  pack — on the rucksack's MOLLE field between the lid straps, on the assault pack's admin pocket — with the white
  Republic emblem printed straight on its face: an alpha-tested decal surface (`gear_decal_republic`, RGBA BGRA8888
  VTF via `vtflib.write_vtf_rgba`, `$alphatest`; `gear_textures.republic_decal`: cut out of `textures/reference/emblem_republic_cog.jpg` by redness, the
  white background dropped, coloured `ARMOR_RED` = the armour's red paint, chipped like the worn kit). A clean copy
  (`gear_cap_emblem`, in the lighter `CAP_EMBLEM_RED` so it reads on the black cap) sits centred on the front of the patrol cap's crown (`CAP_EMBLEM_Z`, `CAP_EMBLEM_W`).
  On the cap's back, centred at the bottom over the earflap fold, a "RASCAL" name tape (`gear_cap_tape`,
  `gear_textures.cap_tape`: the plate carrier's black tape with the lettering in the same `CAP_EMBLEM_RED`; `CAP_TAPE_Z`
  = centre height above the back edge, `CAP_TAPE_W` = width, height a quarter of that).
  All webbing (straps, leg bands, hangers, piping) is black nylon; the pack's padded shoulder straps are black cordura (`gear_black`).
  Weathering: the plate carrier and both packs are battle-worn — `worn()` in build_gear.py (wrapped round their entries in
  `GROUPS`) points them at `*_worn` materials made by `gear_textures.weathered()`: sun-faded patches, grime, dust in the
  weave, dried mud spatter, abrasion scuffs, blaster scorches (some burnt through), rips (some with OD zig-zag field
  repairs), nicks; webbing with frayed/nicked edges; hardware with chipped paint and scratches. Fabric worn textures are
  2x2 tiles of the clean pattern (UVs halved, `WORN_UV`) so damage repeats less. Name tapes and the IFAK emblem are
  weathered too (they're only on the carrier/packs). Belt, holster and thigh pouch keep the clean textures; wrap their
  builders in `worn()` to weather them as well. Strengths: constants/factors in the weathering section of gear_textures.py.

  Shoulder patch (own bodygroup `patch`, always on): AIRBORNE tab over the eagle shield, on the outer face of the wearer's
  right (-x) shoulder bell (`build_patch`: ray-cast onto the pauldron, sized along the curved surface, up along the upper
  arm; skinned with the pauldron's own weights). Texture `gear_patch_airborne` is made from
  `textures/reference/patch_airborne.png` (`gear_textures.patch_airborne`: white background cut out to alpha, upscaled,
  twill weave + dust; alpha-tested). Size/placement: `PATCH_H`, `PATCH_AT`, `PATCH_FWD`.
  Left (+x) shoulder: the Coruscant Guard emblem printed in black on the pauldron (same `patch` bodygroup and placement,
  `shoulder_decal`), texture `gear_decal_coruscant` from `textures/reference/emblem_coruscant_guard.png`
  (`gear_textures.coruscant_emblem`: alpha from the image's darkness, near-black colour, chipped/scuffed paint).
  Size/placement: `EMBLEM_H`, `EMBLEM_AT`, `EMBLEM_FWD`.
  Both are centred on their shoulder plate automatically (`plate_centre`: rays along the decal's outward direction map
  the plate's outward face, the decal goes in the middle of it; `*_AT` is only where the search starts). Fine-tune with
  `PLATE_NUDGE` (across, up per side; the AIRBORNE patch sits 0.45 lower so the tab + shield read balanced).

  Wrist computer (own bodygroup `wristpad`), worn with every loadout and skin: option 0 fitted to the bare forearm
  (tactical kit / no loadout), option 1 (`build_wristpad(arc=True)`) fitted over the ARC gauntlet (the ARC gear; its
  light attachments are `wrist_screen_arc*`); the lua picks one by loadout. On the back of the right forearm (`build_wristpad`): dark curved housing
  bent round the gauntlet (`ArmFrame`/`bent_box`), recessed screen in a raised bezel, side buttons on the thumb side, two
  webbing straps round the arm with a buckle underneath; rigid on R_Forearm. Size/placement: `WRIST_H`, `WRIST_HALF_W`,
  `WRIST_TURN`, `WRIST_T`. Screen `gear_wrist_screen` (`gear_textures.wrist_screen`: HUD with radar, RASCAL readouts,
  signal bars, heartbeat trace) is fully self-illuminated (`$selfillum` + `$selfillumtint`, `SELFILLUM_TINT`).
  It is also a light source that shines outward only: the QC gets attachments `wrist_screen` just in front of the screen
  (`WRIST_LIGHT_OUT`) and `wrist_screen_aim` further out along its normal (`WRIST_AIM_OUT`); `signalshock_gear.lua` aims
  a projected light (`ProjectedTexture`, soft wide cone, shadowed) from one toward the other, so it lights what's in
  front of the screen and not the forearm (`SCREEN_COLOR`/`SCREEN_BRIGHTNESS`/`SCREEN_FOV`/`SCREEN_RANGE`; console
  `signalshock_screenlight 0|1`, `signalshock_screenlight_shadows 0|1`). Screen colour: `SCREEN_RGB` in gear_textures.py and `SCREEN_COLOR` in the lua, keep in step.
  Black skin: the gear model has a second skin family (`$texturegroup` in `write_qc`) swapping the screen for
  `gear_wrist_screen_red` (`SCREEN_RGB_RED`); the lua sets the gear's skin to the body's, and the screen light turns
  `SCREEN_COLOR_RED` on skin 1.

  Patrol cap (gear bodygroup `cap`, `build_cap`): black patrol cap for the bare head, fitted to the head (hull of the
  head's cross-sections + `CAP_CLR`), near-vertical crown with a flat top, earflap fold band with a crease seam, seams
  round the top and up the back, rolled hem, lining, a short bill sloping down `CAP_BILL_DROP`. Worn the US Army way:
  pulled down level, the bill just above the eyebrows (covers the "0312" tattoo). Fabric `gear_cap` (black ripstop, `gear_textures.cap_fabric`). Rigid on the
  head bone. Shape: `CAP_EDGE`, `CAP_TOP`, `CAP_TAPER`, `CAP_BILL*`, `CAP_FLAP_H`.
  Beret (`build_beret`, same gear bodygroup `headwear`, option 1): black wool beret (`gear_beret` felt), leather
  sweatband (`gear_beret_band`) with tie ends at the back, worn the US Army way (band straight across the forehead just
  under an inch above the eyebrows, covering the tattoo; `BERET_EDGE`), stiffened front over the wearer's left eye, crown pulled over
  and draped down to the right ear, shaped after `textures/reference/beret_worn_ref.jpg`: left side tight to the head,
  styled after `textures/reference/beret_style_ref.png`: worn low (thin black band just above the eyebrows,
  `BERET_BAND_H`), a tall full dome highest toward the wearer's left, the excess crown puffed out over the right side and
  forward over the right temple down to brow level, standing off the head, with soft creases where it gathers
  (`BERET_CREASE`). By azimuth:
  `BERET_RIM` (fold radius/height), `BERET_BULGE` (fullness), `BERET_FOLD` (which way the fabric runs over the fold:
  turning in on the stiff left, the lip curling out on the drape); `BERET_TOP` = crown centre.
  On the stiffener: the flash (`gear_flash`, drawn procedurally after `textures/reference/flash_ref.png`: blue shield,
  yellow bend top-left to bottom-right, yellow border, satin-stitch shading; alpha-tested), and on the flash the crest
  pin (`gear_pin`, cut out of `textures/reference/pin_wings_of_the_eagle.png`, gold-tone metal edge; alpha-tested).
  The pin catches light: Source only does phong with a `$bumpmap`, so it gets `gear_pin_normal` (`gear_textures.pin_normal`:
  bevels from the artwork's edges and colour steps, raised rim; alpha = phong/envmap mask, metal rim/silver strong,
  enamel weak), a tight warm highlight and a faint `env_cubemap` reflection (`VMT_EXTRA["gear_pin"]`). Highlights move
  with real lights (sun, lamps, flashlights, the wrist screen). Other gear materials have `$phong` but no bumpmap, so no
  phong; add a `NORMAL_MAPS`/`VMT_EXTRA` entry to give one the same treatment.
  Placement: `BERET_FLASH_AT`, `BERET_FLASH_H`, `BERET_PIN_W`. Reference photo: `textures/reference/beret_ref.png`.
  Headwear selector: the body model's "headwear" bodygroup = Jajoff's "helmet attachments II" (shade / helmet plate)
  renamed by `patch_bodygroups.py`: 0 = none, 1 = sun visor / patrol cap, 2 = beret (`helmet_plate` VMT gets `$no_draw`;
  no options added or removed, the structure is unchanged). The lua shows the picked headwear only when the helmet is off
  (body `helmet` = 1), and while one is on it hides the hair style (the hair material swapped for `signalshock/nodraw` on
  that entity), leaving the painted buzz cut. Pre-patch model: `_backup_model/signalshock.pre_cap.mdl`.
  Note: `preview_gear.py`/software previews show gear textures upside-down (mirrored text); in game they're right.

## Workflow
- Hand edits: edit `textures/*.png` (keep the size), then `python tools/build_textures.py`.
- Tweak the helmet design: edit `draw_design()` in `tools/paint_helmet.py`, run it, then build.
  (Running it overwrites `textures/helmet.png`.)
- Restart Gmod (or change map) → Playermodel menu → **Signal Shock**.
- Showcase: `showcase_addon/` (link as `garrysmod/addons/ss_showcase`) puts an idling copy with gear in front of you on map
  load. Console: `ss_show` (bring it back in front), `ss_spin` (turntable on/off), `ss_hide`, `ss_pack 0-4`, `ss_loadout 0|1|2`, `ss_bg "<bodygroup>" <value>` (any bodygroup by name), `ss_bglist` (every bodygroup and option, as menus list them), `ss_skin 0|1`,
  `ss_anim idle|walk|run`. Starting pack / animation: `garrysmod/data/ss_showcase_pack.txt` (0/1/2) and `ss_showcase_anim.txt` (idle/walk/run).
