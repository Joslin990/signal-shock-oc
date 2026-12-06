-- Local-only: puts Signal Shock models (with their gear) in front of the player when the map loads.
-- Two modes (data/ss_showcase_mode.txt: "lineup" or "single", default single):
--   lineup: a labelled row of models, one per variant we made (packs, bare head, hair, patrol cap, beret)
--   single: one idling copy
-- Console: ss_lineup (row of variants), ss_show (single copy in front of you), ss_spin [0/1] (turntable), ss_hide,
-- ss_pack <0-4> (0 = standard: ARC pack / rucksack by loadout, 1 = rucksack, 2 = assault pack, 3 = ARC pack, 4 = none), ss_loadout <0-2> (0 = ARC gear,
-- 1 = tactical kit, 2 = none), ss_skin <0-1> (0 = white, 1 = black), ss_anim idle|walk|run (play in place).
local MDL = "models/signalshock/signalshock.mdl"
local ANIMS = { idle = "idle_all_01", walk = "walk_all", run = "run_all_01" }
local DIST = 90
local models, spin = {}, false            -- { ent = ClientsideModel, label = string|nil }

-- variants for the lineup: label + body bodygroups by name (loadout 0 = ARC gear, 1 = tactical kit; helmet 1 = bare
-- head; headwear 1 = sun visor / patrol cap, 2 = beret; backpack, any loadout: 0 = standard (ARC pack / rucksack),
-- 1 = rucksack, 2 = assault pack, 3 = ARC pack, 4 = none). The ARC gear is in the middle of the row, in front of you.
local LINEUP = {
	{ "Tactical kit\n(rucksack)",     { loadout = 1, backpack = 0 } },
	{ "Tactical kit\n(assault pack)", { loadout = 1, backpack = 2 } },
	{ "Commander visor",              { backpack = 4, ["helmet attachments I"] = 1 } },
	{ "Sun visor",                    { backpack = 4, headwear = 1 } },
	{ "ARC gear",                     { backpack = 4 } },
	{ "Black skin\n(ARC gear)",       { backpack = 4, skin = 1 } },
	{ "ARC gear\n+ ARC pack",         { backpack = 0 } },
	{ "ARC gear\n+ rucksack",         { backpack = 1 } },
	{ "ARC gear\n+ assault pack",     { backpack = 2 } },
	{ "Bare head\n(buzz cut, 0312)",  { backpack = 4, helmet = 1, hair = 0 } },
	{ "Patrol cap",                   { backpack = 4, helmet = 1, headwear = 1 } },
	{ "Beret\n(flash + pin)",         { backpack = 4, helmet = 1, headwear = 2 } },
}
local SPACING = 46

local function remove()
	for _, m in ipairs(models) do
		if IsValid(m.ent) then
			if SignalShockGear then SignalShockGear.Detach(m.ent) end
			m.ent:Remove()
		end
	end
	models = {}
end

local function startAnim(ent)
	-- starting animation: data/ss_showcase_anim.txt (idle / walk / run or a sequence name), default idle
	local a = string.Trim(file.Read("ss_showcase_anim.txt", "DATA") or "")
	local seq = ent:LookupSequence(ANIMS[a] or (a ~= "" and a) or "idle_all_01")
	if not seq or seq < 0 then seq = ent:LookupSequence("idle_all_01") end
	if seq and seq >= 0 then ent:ResetSequence(seq) end
end

local function spawnAt(pos, yaw, groups, label, opts)
	local ent = ClientsideModel(MDL, RENDERGROUP_OPAQUE)
	if not IsValid(ent) then print("[ss_showcase] could not create " .. MDL) return end
	local down = util.TraceLine({ start = pos + Vector(0, 0, 60), endpos = pos - Vector(0, 0, 300) })
	ent:SetPos(down.HitPos)
	ent:SetAngles(Angle(0, yaw, 0))
	startAnim(ent)
	for name, v in pairs(groups or {}) do
		if name == "skin" then ent:SetSkin(v) else
			local bg = ent:FindBodygroupByName(name)
			if bg >= 0 then ent:SetBodygroup(bg, v) end
		end
	end
	opts = opts or {}
	if SignalShockGear and not opts.nogear then SignalShockGear.Attach(ent) end
	models[#models + 1] = { ent = ent, label = label }
	return ent
end

local function show()
	local ply = LocalPlayer()
	if not IsValid(ply) then return end
	remove()
	local fwd = ply:EyeAngles():Forward(); fwd.z = 0; fwd:Normalize()
	local start = ply:GetPos() + Vector(0, 0, 40)
	local tr = util.TraceLine({ start = start, endpos = start + fwd * DIST, filter = ply })
	local spot = tr.HitPos - fwd * 20 * (tr.Hit and 1 or 0)
	-- starting pack: data/ss_showcase_pack.txt (0 = standard, 1 = rucksack, 2 = assault pack, 3 = ARC pack, 4 = none)
	local pack = tonumber(file.Read("ss_showcase_pack.txt", "DATA") or "")
	spawnAt(spot, (-fwd):Angle().y, { backpack = pack }, nil)
end

local function lineup()
	local ply = LocalPlayer()
	if not IsValid(ply) then return end
	remove()
	local fwd = ply:EyeAngles():Forward(); fwd.z = 0; fwd:Normalize()
	local right = fwd:Cross(Vector(0, 0, 1))
	local centre = ply:GetPos() + fwd * 170
	local n = #LINEUP
	for i, v in ipairs(LINEUP) do
		local off = (i - (n + 1) / 2) * SPACING
		spawnAt(centre + right * off, (-fwd):Angle().y, v[2], v[1], v[3])
	end
end

local function start()
	local mode = string.Trim(file.Read("ss_showcase_mode.txt", "DATA") or "")
	if mode == "lineup" then lineup() else show() end
end

hook.Add("Think", "ss_showcase", function()
	for _, m in ipairs(models) do
		local ent = m.ent
		if IsValid(ent) then
			local d = ent:SequenceDuration()
			if d and d > 0 then ent:SetCycle((CurTime() / d) % 1) end
			if spin then
				local a = ent:GetAngles(); a.y = a.y + FrameTime() * 30; ent:SetAngles(a)
			end
		end
	end
end)

-- labels above the lineup, turned to face the viewer
hook.Add("PostDrawTranslucentRenderables", "ss_showcase_labels", function(depth, sky)
	if depth or sky then return end
	local eye = EyePos()
	for _, m in ipairs(models) do
		if m.label and IsValid(m.ent) then
			local p = m.ent:GetPos() + Vector(0, 0, 84)
			local dir = eye - p; dir.z = 0
			local ang = dir:Angle(); ang:RotateAroundAxis(ang:Up(), 90); ang:RotateAroundAxis(ang:Forward(), 90)
			cam.Start3D2D(p, ang, 0.12)
				local y = 0
				for line in string.gmatch(m.label, "[^\n]+") do
					draw.SimpleTextOutlined(line, "DermaLarge", 0, y, color_white, TEXT_ALIGN_CENTER, TEXT_ALIGN_BOTTOM, 2, color_black)
					y = y + 34
				end
			cam.End3D2D()
		end
	end
end)

hook.Add("InitPostEntity", "ss_showcase", function() timer.Simple(3, start) end)   -- after the spawn view settles
if IsValid(LocalPlayer()) then timer.Simple(0.5, start) end -- lua refresh while in game

concommand.Add("ss_pack", function(_, _, args) -- 0 = standard, 1 = rucksack, 2 = assault pack, 3 = ARC pack, 4 = none
	for _, m in ipairs(models) do
		if IsValid(m.ent) then
			local bg = m.ent:FindBodygroupByName("backpack")
			if bg >= 0 then m.ent:SetBodygroup(bg, tonumber(args[1]) or 0) end
		end
	end
end)
-- ss_anim idle|walk|run (or any sequence name): plays it in place, e.g. to watch the grenades' jiggle sway
concommand.Add("ss_anim", function(_, _, args)
	local name = ANIMS[args[1] or "idle"] or args[1]
	for _, m in ipairs(models) do
		if IsValid(m.ent) then
			local seq = m.ent:LookupSequence(name)
			if seq and seq >= 0 then m.ent:ResetSequence(seq) else print("[ss_showcase] no sequence " .. tostring(name)) end
		end
	end
end)
concommand.Add("ss_loadout", function(_, _, args) -- 0 = ARC gear, 1 = tactical kit, 2 = none (all shown models)
	for _, m in ipairs(models) do
		if IsValid(m.ent) then
			local bg = m.ent:FindBodygroupByName("loadout")
			if bg >= 0 then m.ent:SetBodygroup(bg, tonumber(args[1]) or 0) end
		end
	end
end)
-- ss_bg "<bodygroup name>" <value>: any body bodygroup by name, e.g. ss_bg vest 1, ss_bg "wrist computer" 1
concommand.Add("ss_bg", function(_, _, args)
	for _, m in ipairs(models) do
		if IsValid(m.ent) then
			local bg = m.ent:FindBodygroupByName(args[1] or "")
			if bg >= 0 then m.ent:SetBodygroup(bg, tonumber(args[2]) or 0) else print("[ss_showcase] no bodygroup " .. tostring(args[1])) end
		end
	end
end)
-- ss_bglist: every bodygroup and option of the body model, as bodygroup menus see them
concommand.Add("ss_bglist", function()
	local m = models[1]
	if not (m and IsValid(m.ent)) then print("[ss_showcase] nothing shown (ss_show)") return end
	for _, g in ipairs(m.ent:GetBodyGroups()) do
		local opts = {}
		for i = 0, g.num - 1 do opts[#opts + 1] = i .. "=" .. tostring(g.submodels[i]) end
		print(string.format("%2d %-22s %s", g.id, g.name, table.concat(opts, ", ")))
	end
end)
concommand.Add("ss_skin", function(_, _, args) -- 0 = white, 1 = black (all shown models)
	for _, m in ipairs(models) do
		if IsValid(m.ent) then m.ent:SetSkin(tonumber(args[1]) or 0) end
	end
end)
concommand.Add("ss_show", show)
concommand.Add("ss_lineup", lineup)
concommand.Add("ss_hide", remove)
concommand.Add("ss_spin", function(_, _, args) spin = args[1] == nil and not spin or args[1] == "1" end)
