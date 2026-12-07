-- Signal Shock tactical gear: bonemerges models/signalshock/signalshock_gear.mdl onto anything using the
-- Signal Shock playermodel (players, and the preview helper's models via SignalShockGear.Attach).
-- Bodygroups of the gear model: belt, vest, holster, thighpouch, backpack, patch, wristpad, headwear, kamastraps (all
-- on by default; the lua sets each from the wearer's own bodygroups, see below), so every option is picked through the
-- body model's bodygroups and works from any bodygroup menu, server-side ones included.

SignalShockGear = SignalShockGear or {}
local BODY = "models/signalshock/signalshock.mdl"
local GEAR = "models/signalshock/signalshock_gear.mdl"
local ARC = "models/signalshock/signalshock_arc.mdl"   -- recoloured ARC equipment (tools/setup_arc.py, paint_arc.py)
local attached = {}

local function hidden(parent)
	if not IsValid(parent) or parent:GetNoDraw() then return true end
	if parent:IsPlayer() then
		if not parent:Alive() then return true end
		if parent == LocalPlayer() and not parent:ShouldDrawLocalPlayer() then return true end
	end
	return false
end

function SignalShockGear.Attach(ent)
	if not IsValid(ent) then return end
	local g = attached[ent]
	if IsValid(g) then return g end
	g = ClientsideModel(GEAR, RENDERGROUP_OPAQUE)
	if not IsValid(g) then return end
	g:SetParent(ent)
	g:AddEffects(EF_BONEMERGE)
	g:CallOnRemove("SignalShockScreenLight", function(self)
		if self.ScreenPT and self.ScreenPT:IsValid() then self.ScreenPT:Remove() end
	end)
	g:SetPos(ent:GetPos())
	g:SetAngles(ent:GetAngles())
	g.RenderOverride = function(self)
		if not self.ForceDraw and hidden(self:GetParent()) then return end
		self:DrawModel()
	end
	-- ARC equipment: Jajoff's ARC trooper with its own body/helmet/head drawing nothing ($no_draw in its VMTs), so
	-- only the gear shows. Parented to the gear model's draw so it hides with it.
	local a = ClientsideModel(ARC, RENDERGROUP_OPAQUE)
	if IsValid(a) then
		a:SetParent(ent)
		a:AddEffects(EF_BONEMERGE)
		a:SetPos(ent:GetPos())
		a:SetAngles(ent:GetAngles())
		a.RenderOverride = function(self)
			if not self.ForceDraw and (self.SSOff or hidden(self:GetParent())) then return end
			self:DrawModel()
		end
		g.ARC = a
		g:CallOnRemove("SignalShockARC", function(self) if IsValid(self.ARC) then self.ARC:Remove() end end)
	end
	attached[ent] = g
	return g
end

local restoreHair

function SignalShockGear.Detach(ent)
	if IsValid(ent) then restoreHair(ent) end
	local g = attached[ent]
	if IsValid(g) then g:Remove() end
	attached[ent] = nil
end

-- The pack follows the wearer's own "backpack" bodygroup (patched in the body model to draw nothing, so bodygroup menus
-- that act on the player pick the pack): see PACK_* below.
-- Headwear (gear bodygroup "headwear": 0 = patrol cap, 1 = beret, 2 = blank): worn when the wearer's helmet is off (body
-- "helmet" = 1), picked by the body's "headwear" bodygroup (Jajoff's "helmet attachments II", renamed by
-- tools/patch_bodygroups.py): 0 = none, 1 = patrol cap, 2 = beret. Under the headwear the hair style is hidden (the hair
-- material swapped for an invisible one on that entity, locally), so only the black buzz cut painted on the scalp
-- shows; it comes back when the headwear is off.
-- Sun visor: the body's own "headwear" option 1 mesh is Jajoff's sun visor (shade.smd, painted like the helmet by
-- tools/paint_visor.py), so with the helmet on, headwear 1 = sun visor. With the helmet off that option is the patrol
-- cap, and the shade (which would float where the helmet was) is hidden the same way as the hair.
local NODRAW = "signalshock/nodraw"

local function headwear(ent)                          -- 0 = none, 1 = patrol cap, 2 = beret
	local h, c = ent:FindBodygroupByName("helmet"), ent:FindBodygroupByName("headwear")
	if h < 0 or c < 0 or ent:GetBodygroup(h) ~= 1 then return 0 end
	return ent:GetBodygroup(c)
end

local function matIndex(ent, name)                    -- sub-material index of signalshock/<name> on the body
	local mdl = ent:GetModel()
	if ent.SSMatModel ~= mdl then
		ent.SSMatModel, ent.SSMatIdx = mdl, {}
		for i, m in ipairs(ent:GetMaterials()) do
			local n = string.match(string.lower(m), "^signalshock/(.+)$")
			if n then ent.SSMatIdx[n] = i - 1 end
		end
	end
	return ent.SSMatIdx[name]
end

local function setHidden(ent, name, hide)             -- local, per entity; tracked so it can be undone
	local i = matIndex(ent, name)
	if not i then return end
	ent.SSHidden = ent.SSHidden or {}
	if hide then
		if ent:GetSubMaterial(i) ~= NODRAW then ent:SetSubMaterial(i, NODRAW) end
		ent.SSHidden[name] = i
	elseif ent.SSHidden[name] then
		if ent:GetSubMaterial(i) == NODRAW then ent:SetSubMaterial(i, "") end
		ent.SSHidden[name] = nil
	end
end

restoreHair = function(ent)                            -- undo every sub-material this file hid (hair, sun visor)
	for name in pairs(ent.SSHidden or {}) do setHidden(ent, name, false) end
end

-- Loadout (body bodygroup "loadout", Jajoff's "chest attachments I" renamed by tools/patch_bodygroups.py):
-- 0 = ARC gear (the default), 1 = tactical kit, 2 = tactical kit without the vest, 3 = tactical kit with only the vest,
-- 4 = none. With the ARC gear the kit's pieces are blanked (the gear's crossed kama straps are worn instead). The
-- "backpack" selector works with every loadout (PACK_* below), and so does the headwear.
local LOADOUT_ARC = 0
local KIT = { "belt", "vest", "holster", "thighpouch", "patch" }
local KIT_PIECES = {                                   -- tactical loadouts -> the gear pieces they wear
	[1] = { belt = true, vest = true, holster = true, thighpouch = true, patch = true },
	[2] = { belt = true, holster = true, thighpouch = true, patch = true },
	[3] = { vest = true, patch = true },
}
-- Extras (body bodygroup "extras", added by tools/add_gear_selectors.py: blank options, a selector only) turn the small
-- pieces off: 0 = all, 1 = no shoulder patches, 2 = no wrist computer, 3 = no kama straps, 4 = none. Each piece still
-- shows only with its loadout (patches: tactical kit, kama straps: ARC gear, wrist computer: any).
local EXTRAS = { patch = 1, wristpad = 2, kamastraps = 3 }   -- gear piece -> the "extras" option that hides it
local EXTRAS_NONE = 4

local function pieceOn(ent, piece)                     -- the wearer's extras choice for a piece (no selector = on)
	local bg = ent:FindBodygroupByName("extras")
	if bg < 0 then return true end
	local v = ent:GetBodygroup(bg)
	return v ~= EXTRAS_NONE and v ~= EXTRAS[piece]
end
-- wrist computer: worn with every loadout; 0 = fitted to the bare forearm, 1 = over the ARC gauntlet
local WRIST_BODY, WRIST_ARC = 0, 1
local ARC_PACK_ON, ARC_PACK_OFF = 0, 2                 -- the ARC model's "backpack" options: backpack_arc / blank
-- Body "backpack" options (tools/patch_bodygroups.py), with every loadout: 0 = the loadout's standard pack (ARC gear: ARC
-- backpack, tactical kit: rucksack, no loadout: none), 1 = rucksack, 2 = assault pack (gear model), 3 = ARC backpack
-- (ARC model; with another loadout the ARC model shows only its backpack), 4 = none.
local PACK_STANDARD, PACK_RUCKSACK, PACK_ASSAULT, PACK_ARC, PACK_NONE = 0, 1, 2, 3, 4

local function arcGroups(a)                            -- the ARC model's bodygroups and each one's blank option
	if a.SSGroups then return a.SSGroups end
	local t = {}
	for _, grp in ipairs(a:GetBodyGroups()) do
		local blank
		for i = 0, grp.num - 1 do                      -- Gmod names a blank (mesh-less) option "empty"
			local n = grp.submodels[i] or ""
			if n == "" or n == "empty" then blank = i break end
		end
		t[#t + 1] = { id = grp.id, name = grp.name, blank = blank }
	end
	a.SSGroups = t
	return t
end

local function setGroup(e, name, v)
	local bg = e:FindBodygroupByName(name)
	if bg < 0 then return end
	if v == "blank" then v = e:GetBodygroupCount(bg) - 1 end
	if e:GetBodygroup(bg) ~= v then e:SetBodygroup(bg, v) end
end

local function syncBodygroups(ent, g)
	local lb = ent:FindBodygroupByName("loadout")
	if not lb then return end                          -- no model (an entity being removed)
	local loadout = lb >= 0 and ent:GetBodygroup(lb) or 1
	local src = ent:FindBodygroupByName("backpack")
	local pack = src >= 0 and ent:GetBodygroup(src) or 0
	local kit = KIT_PIECES[loadout]                      -- nil: not a tactical loadout
	for _, name in ipairs(KIT) do
		setGroup(g, name, (kit and kit[name] and (name ~= "patch" or pieceOn(ent, "patch"))) and 0 or "blank")
	end
	setGroup(g, "kamastraps", (loadout == LOADOUT_ARC and pieceOn(ent, "kamastraps")) and 0 or "blank")   -- over the ARC kama
	setGroup(g, "wristpad", not pieceOn(ent, "wristpad") and "blank" or loadout == LOADOUT_ARC and WRIST_ARC or WRIST_BODY)
	local choice = pack                                 -- the pack worn, with every loadout (see PACK_* above)
	if choice == PACK_STANDARD then choice = (loadout == LOADOUT_ARC and PACK_ARC) or (kit and PACK_RUCKSACK) or PACK_NONE end
	setGroup(g, "backpack", (choice == PACK_RUCKSACK and 0) or (choice == PACK_ASSAULT and 1) or "blank")
	local a = g.ARC
	if IsValid(a) then
		local arcPack = choice == PACK_ARC
		a.SSOff = loadout ~= LOADOUT_ARC and not arcPack
		local packOnly = loadout ~= LOADOUT_ARC                 -- other loadouts: only the ARC model's backpack shows
		for _, grp in ipairs(arcGroups(a)) do
			local v
			if grp.name == "backpack" then v = arcPack and ARC_PACK_ON or ARC_PACK_OFF
			elseif grp.name == "gunpouch R" or grp.name == "gunpouch L" then v = grp.blank or 0   -- no pistol holsters
			else v = packOnly and grp.blank or 0 end
			if a:GetBodygroup(grp.id) ~= v then a:SetBodygroup(grp.id, v) end
		end
		if a:GetSkin() ~= ent:GetSkin() then a:SetSkin(ent:GetSkin()) end   -- skin 1 = black armour (make_dark_skin.py)
	end
	if g:GetSkin() ~= ent:GetSkin() then g:SetSkin(ent:GetSkin()) end       -- gear skin 1 = red wrist screen
	local hw = headwear(ent)
	local on = hw >= 1
	local cg = g:FindBodygroupByName("headwear")
	if cg >= 0 then
		local v = on and math.min(hw - 1, g:GetBodygroupCount(cg) - 2) or g:GetBodygroupCount(cg) - 1   -- last = blank
		if g:GetBodygroup(cg) ~= v then g:SetBodygroup(cg, v) end
	end
	setHidden(ent, "hair", on)
	local h = ent:FindBodygroupByName("helmet")
	setHidden(ent, "shade", h >= 0 and ent:GetBodygroup(h) == 1)        -- helmet off: no sun visor
end

-- Previews (bodygroup menus such as Closetter, the Playermodel menu, any panel or entity that draws the model from lua):
-- a preview's entity is a NoDraw clientside model that the menu draws itself with ent:DrawModel(), so the gear (hidden
-- with a NoDraw parent) never showed there and changing the loadout, pack, headwear or extras changed nothing in
-- the preview. Entity.DrawModel is wrapped below, so it doesn't matter how a menu builds its panel: whenever lua draws a
-- non-player entity with the Signal Shock model, the gear is synced to that entity's bodygroups and drawn right after
-- it, in the same view, lighting and scissor. Players are drawn by the engine with their gear attached, so they're
-- skipped. The preview entity is removed with its menu; the Think loop then removes its gear.
-- ForceDraw: a lua DrawModel call runs the entity's RenderOverride, and the gear's skips drawing when its parent is
-- hidden, which a preview entity always is (NoDraw), so without it the preview drew no gear at all.
local function forceDraw(e)
	e.ForceDraw = true
	local ok, err = pcall(e.DrawModel, e)
	e.ForceDraw = nil
	if not ok then error(err, 0) end
end

local function drawPanelGear(ent)
	local g = SignalShockGear.Attach(ent)
	if not IsValid(g) then return end
	ent.SSPreview = true                                 -- drawn by a menu: no world lights for it (Think loop)
	syncBodygroups(ent, g)
	forceDraw(g)
	if IsValid(g.ARC) and not g.ARC.SSOff then forceDraw(g.ARC) end
end

function SignalShockGear.Get(ent) return attached[ent] end          -- the entity's gear model, if attached
function SignalShockGear.Sync(ent)                                   -- apply the entity's bodygroups to its gear now
	local g = attached[ent]
	if IsValid(ent) and IsValid(g) then syncBodygroups(ent, g) end
	return g
end

-- Entity.DrawModel wrapper (see drawPanelGear above). Cheap for every other model: one cached table lookup by model path.
-- The original is kept across lua refreshes (SignalShockGear.OrigDrawModel), so refreshing never wraps the wrapper.
local ENTITY = FindMetaTable("Entity")
SignalShockGear.OrigDrawModel = SignalShockGear.OrigDrawModel or ENTITY.DrawModel
local origDrawModel = SignalShockGear.OrigDrawModel
local isBody = setmetatable({}, { __index = function(t, m) local v = string.lower(m) == BODY; t[m] = v; return v end })
local inGear = false
ENTITY.DrawModel = function(self, ...)
	local r = origDrawModel(self, ...)
	if inGear then return r end
	local m = self:GetModel()
	if m and isBody[m] and not self:IsPlayer() then
		inGear = true
		local ok, err = pcall(drawPanelGear, self)
		inGear = false
		if not ok then ErrorNoHalt(tostring(err) .. " (Signal Shock preview gear)\n") end
	end
	return r
end

-- Wrist computer (gear bodygroup "wristpad") on the right forearm: its screen is self-illuminated in the material, and
-- this makes it a light source too: a projected light (soft wide cone, like a screen's glow) shines from the gear's
-- "wrist_screen" attachment (just in front of the screen) toward "wrist_screen_aim" (out along the screen's normal), so
-- it lights what's in front of the screen and not the forearm it sits on. Shadowed, so it doesn't shine through walls.
-- Console: signalshock_screenlight 0/1, signalshock_screenlight_shadows 0/1.
local SCREEN_COLOR = Color(70, 205, 255)               -- matches SCREEN_RGB in tools/gear/gear_textures.py
local SCREEN_COLOR_RED = Color(255, 40, 28)            -- black skin: red screen (SCREEN_RGB_RED)
local SCREEN_BRIGHTNESS = 2.0
local SCREEN_FOV = 130                                  -- cone width (degrees)
local SCREEN_RANGE = 140                                -- how far it reaches
local SCREEN_TEXTURE = "effects/flashlight/soft"
local cvLight = CreateClientConVar("signalshock_screenlight", "1", true, false, "Signal Shock wrist screen casts light")
local cvShadows = CreateClientConVar("signalshock_screenlight_shadows", "1", true, false, "Signal Shock wrist screen light casts shadows")

local function screenLightOff(g)
	if g.ScreenPT and g.ScreenPT:IsValid() then g.ScreenPT:Remove() end
	g.ScreenPT = nil
end

local function screenLightPose(ent, g)
	if not cvLight:GetBool() then return end
	if not IsValid(ent) or ent:GetNoDraw() or (ent:IsPlayer() and not ent:Alive()) then return end
	if ent:IsDormant() then return end
	local grp = g.WristGroup
	if grp == nil then grp = g:FindBodygroupByName("wristpad"); g.WristGroup = grp end
	if grp < 0 then return end
	local v = g:GetBodygroup(grp)                               -- 0 = bare forearm, 1 = over the ARC gauntlet, 2 = blank
	if v > WRIST_ARC then return end
	if g.WristAtt == nil then
		g.WristAtt = { [WRIST_BODY] = { g:LookupAttachment("wrist_screen"), g:LookupAttachment("wrist_screen_aim") },
			[WRIST_ARC] = { g:LookupAttachment("wrist_screen_arc"), g:LookupAttachment("wrist_screen_arc_aim") } }
	end
	local at = g.WristAtt[v]
	if not (at[1] and at[1] > 0 and at[2] and at[2] > 0) then return end
	local a, b = g:GetAttachment(at[1]), g:GetAttachment(at[2])
	if not (a and b) then return end
	local dir = b.Pos - a.Pos
	if dir:LengthSqr() < 1e-4 then return end
	return a.Pos, dir:Angle()
end

local function screenLight(ent, g)
	local pos, ang = screenLightPose(ent, g)
	if not pos then screenLightOff(g) return end
	local pt = g.ScreenPT
	if not (pt and pt:IsValid()) then
		pt = ProjectedTexture()
		if not pt then return end
		pt:SetTexture(SCREEN_TEXTURE)
		pt:SetFOV(SCREEN_FOV)
		pt:SetNearZ(1)
		pt:SetFarZ(SCREEN_RANGE)
		g.ScreenPT = pt; g.ScreenRed = nil
	end
	local red = g:GetSkin() == 1
	if g.ScreenRed ~= red then pt:SetColor(red and SCREEN_COLOR_RED or SCREEN_COLOR); g.ScreenRed = red end
	local t = CurTime()
	pt:SetBrightness(SCREEN_BRIGHTNESS * (0.96 + 0.04 * math.sin(t * 7.3) + 0.015 * math.sin(t * 41)))   -- faint flicker
	pt:SetEnableShadows(cvShadows:GetBool())
	pt:SetPos(pos)
	pt:SetAngles(ang)
	pt:Update()
end

-- Skin 1 (black armour, tools/make_dark_skin.py): the visor lens is red and self-illuminated in its material (an even
-- backlit glow, hottest along the eye slit); this adds a small red light behind the lenses, inside the helmet, centred
-- on the eye slit (the T's crossbar), so it shines out through the visor onto what's in front of the face (the
-- helmet's own outside faces away from it and stays unlit). No sprite: the light shows only as the lit lens and what
-- it lights. Placed from the model's "forward" attachment (head bone): the crossbar's centre is ~3.6 units forward
-- and ~5.0 up of it. Console: signalshock_visorglow 0/1.
local GLOW_COLOR = Color(255, 28, 14)
local GLOW_FWD, GLOW_UP = 2.4, 5.0                  -- behind the crossbar, centred on it
local GLOW_SIZE, GLOW_BRIGHTNESS = 44, 2.2
local cvGlow = CreateClientConVar("signalshock_visorglow", "1", true, false, "Signal Shock dark skin: red visor glow")

local function visorPos(ent)
	if ent:GetSkin() ~= 1 then return end
	local h = ent:FindBodygroupByName("helmet")
	if h >= 0 and ent:GetBodygroup(h) ~= 0 then return end            -- helmet off
	if hidden(ent) or ent:IsDormant() then return end
	local att = ent:LookupAttachment("forward")
	if not att or att <= 0 then return end
	local a = ent:GetAttachment(att)
	if not a then return end
	return a.Pos + a.Ang:Forward() * GLOW_FWD - a.Ang:Right() * GLOW_UP
end

local function visorLight(ent, id)
	if not cvGlow:GetBool() then return end
	local pos = visorPos(ent)
	if not pos then return end
	local d = DynamicLight(id)
	if not d then return end
	d.pos = pos
	d.r, d.g, d.b = GLOW_COLOR.r, GLOW_COLOR.g, GLOW_COLOR.b
	d.brightness = GLOW_BRIGHTNESS
	d.size = GLOW_SIZE
	d.decay = 1000
	d.dietime = CurTime() + 0.1
	d.nomodel = false
end

local lightIds = setmetatable({}, { __mode = "k" })
local nextId = 0
local function lightId(ent)
	local id = lightIds[ent]
	if not id then nextId = (nextId + 1) % 512; id = 7000 + nextId; lightIds[ent] = id end
	return id
end

hook.Add("Think", "SignalShockGear", function()
	for _, ply in ipairs(player.GetAll()) do
		local want = string.lower(ply:GetModel() or "") == BODY
		if want then SignalShockGear.Attach(ply) elseif attached[ply] then SignalShockGear.Detach(ply) end
	end
	for ent, g in pairs(attached) do
		if not IsValid(ent) then
			if IsValid(g) then g:Remove() end
			attached[ent] = nil
		elseif string.lower(ent:GetModel() or "") ~= BODY then   -- model changed (or none while being removed)
			SignalShockGear.Detach(ent)
		elseif IsValid(g) then
			syncBodygroups(ent, g)
			if ent.SSPreview then screenLightOff(g) else
				screenLight(ent, g)
				visorLight(ent, lightId(ent))
			end
		end
	end
end)
