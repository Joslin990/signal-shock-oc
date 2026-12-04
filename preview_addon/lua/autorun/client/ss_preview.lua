-- Local-only renderer: captures preview shots of the Signal Shock model to data/ss_preview/
local MDL = "models/signalshock/signalshock.mdl"
local OUT = "ss_preview"
file.CreateDir(OUT)
file.Delete(OUT .. "/done.txt")

hook.Add("HUDShouldDraw", "ss_preview_hidehud", function() return false end)

local ent, gear, wpos, shots, idx, wait, started
local W, H

local function headPos(e)
	e:SetupBones()
	local b = e:LookupBone("ValveBiped.Bip01_Head1")
	if b then local m = e:GetBoneMatrix(b); if m then return m:GetTranslation() end end
	return e:GetPos() + Vector(0, 0, 66)
end

local function orbit(target, yaw, pitch, dist)
	local ang = Angle(pitch, yaw, 0)
	local pos = target - ang:Forward() * dist
	return pos, ang
end

local function setup()
	local ply = LocalPlayer()
	if not IsValid(ply) then return false end
	ent = ClientsideModel(MDL, RENDERGROUP_OPAQUE)
	if not IsValid(ent) then file.Write(OUT .. "/done.txt", "fail: could not create " .. MDL) return false end
	local fwd = ply:EyeAngles():Forward(); fwd.z = 0; fwd:Normalize()
	local tr = util.TraceLine({ start = ply:GetPos() + fwd * 140 + Vector(0,0,50), endpos = ply:GetPos() + fwd * 140 - Vector(0,0,200), filter = ply })
	wpos = tr.HitPos
	ent:SetPos(wpos)
	ent:SetAngles(Angle(0, (-fwd):Angle().y, 0)) -- face the player
	local seq = ent:LookupSequence("idle_all_01")
	if seq and seq >= 0 then ent:ResetSequence(seq); ent:SetCycle(0) end
	ent:SetNoDraw(true)
	ply:SetNoDraw(true)
	if SignalShockGear then
		gear = SignalShockGear.Attach(ent)
		-- the gear hides itself while ent is NoDraw (studio shots draw it by hand)
	end

	local y = ent:GetAngles().y
	local hp = headPos(ent)
	local body = wpos + Vector(0, 0, 38)
	-- {name, mode, target, yaw offset (0 = front), pitch, dist, fov}
	local torso = wpos + Vector(0, 0, 50)
	shots = {
		{ "gear_front",              "studio", body,  180, 0,  135, 40 },
		{ "gear_three_quarter",      "studio", body,  140, 0,  135, 40 },
		{ "gear_side",               "studio", body,  90,  0,  135, 40 },
		{ "gear_back_three_quarter", "studio", body,  40,  0,  135, 40 },
		{ "gear_back",               "studio", body,  0,   0,  135, 40 },
		{ "gear_torso_front",        "studio", torso, 160, 5,  70,  40 },
		{ "gear_torso_side",         "studio", torso, 90,  5,  70,  40 },
		{ "gear_torso_back",         "studio", torso, 20,  10, 70,  40 },
		{ "gear_ingame",             "world",  body,  150, 5,  150, 50 },
	}
	for _, s in ipairs(shots) do s[4] = s[4] + y end
	idx, wait = 1, 120 -- let textures stream in first
	return true
end

local function lightStudio()
	render.SuppressEngineLighting(true)
	render.ResetModelLighting(0.18, 0.18, 0.2)
	local a = ent:GetAngles()
	-- key from front-left-top, rim from back, fill from right
	render.SetModelLighting(BOX_TOP, 0.9, 0.9, 0.92)
	render.SetModelLighting(BOX_FRONT, 0.55, 0.55, 0.58)
	render.SetModelLighting(BOX_BACK, 0.45, 0.47, 0.55)
	render.SetModelLighting(BOX_LEFT, 0.7, 0.68, 0.65)
	render.SetModelLighting(BOX_RIGHT, 0.35, 0.36, 0.4)
	render.SetModelLighting(BOX_BOTTOM, 0.08, 0.08, 0.09)
end

hook.Add("PostRender", "ss_preview_capture", function()
	if not started then
		if not IsValid(LocalPlayer()) then return end
		started = true
		if not setup() then hook.Remove("PostRender", "ss_preview_capture") return end
	end
	if not shots or idx > #shots then return end
	W, H = ScrW(), ScrH()
	local s = shots[idx]
	local pos, ang = orbit(s[3], s[4], s[5], s[6])

	if s[2] == "studio" then
		ent:SetNoDraw(true)
		render.SetViewPort(0, 0, W, H)
		render.Clear(38, 41, 48, 255, true, true)
		cam.Start3D(pos, ang, s[7], 0, 0, W, H, 1, 4000)
			lightStudio()
			ent:DrawModel()
			if IsValid(gear) then gear.ForceDraw = true; gear:SetupBones(); gear:DrawModel(); gear.ForceDraw = false end
			render.SuppressEngineLighting(false)
		cam.End3D()
	else
		ent:SetNoDraw(false)
		render.RenderView({ origin = pos, angles = ang, fov = s[7], x = 0, y = 0, w = W, h = H,
			drawviewmodel = false, drawhud = false, dopostprocess = true })
	end

	wait = wait - 1
	if idx == 1 and wait == 60 then
		-- bone dump: idle pose of the body + bind (reference) pose of a standalone gear model, entity-local 4x4
		local function dump(e, fn)
			e:SetupBones()
			local inv = e:GetWorldTransformMatrix():GetInverseTR()
			local L = {}
			for b = 0, e:GetBoneCount() - 1 do
				local m = e:GetBoneMatrix(b)
				if m then
					local t = (inv * m):ToTable()
					local row = {}
					for r = 1, 3 do for c = 1, 4 do row[#row + 1] = string.format("%.5f", t[r][c]) end end
					L[#L + 1] = e:GetBoneName(b) .. "\t" .. table.concat(row, " ")
				end
			end
			file.Write(OUT .. "/" .. fn, table.concat(L, "\n"))
		end
		dump(ent, "bones_idle.txt")
		local g2 = ClientsideModel("models/signalshock/signalshock_gear.mdl", RENDERGROUP_OPAQUE)
		if IsValid(g2) then
			g2:SetPos(wpos); g2:SetAngles(ent:GetAngles()); g2:SetNoDraw(true)
			g2:ResetSequence(0); g2:SetCycle(0)
			dump(g2, "bones_bind.txt")
			g2:Remove()
		end
	end
	if wait > 0 then return end
	local data = render.Capture({ format = "png", x = 0, y = 0, w = W, h = H, alpha = false })
	if data then file.Write(OUT .. "/" .. s[1] .. ".png", data) end
	idx, wait = idx + 1, 20
	if idx > #shots then file.Write(OUT .. "/done.txt", "ok " .. MDL .. " " .. W .. "x" .. H) end
end)
