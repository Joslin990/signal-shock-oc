-- TEMPORARY preview helper for Signal Shock. Delete this addon after previewing.
local MODEL = "models/signalshock/signalshock.mdl"

if SERVER then
	AddCSLuaFile()
	hook.Add("PlayerSpawn", "ss_preview", function(ply)
		timer.Simple(0.5, function()
			if not IsValid(ply) then return end
			ply:SetModel(MODEL)
			ply:StripWeapons()
			ply:SetupHands()
		end)
	end)
	return
end

-- client: orbit camera + captures
local shots = {
	-- yaw offset from the player's facing (180 = in front of them), distance, height, fov, name
	-- (empty: the studio renderer in client/ss_preview.lua does the captures)
}
local cur, captureNow, active = nil, false, false

local function viewFor(ply, s)
	local yaw = ply:GetRenderAngles().y + s[1]
	local target = ply:GetPos() + Vector(0, 0, s[3])
	local dir = Angle(0, yaw, 0):Forward()
	local origin = target + dir * s[2]
	local ang = (target - origin):Angle()
	return origin, ang, s[4]
end

local function start()
	file.CreateDir("ss_preview")
	file.Delete("ss_preview/done.txt"); file.Delete("ss_preview/done2.txt")
	active = true
	local i = 0
	local function nextShot()
		i = i + 1
		cur = shots[i]
		if not cur then
			active = false
			hook.Remove("CalcView", "ss_preview")
			hook.Remove("ShouldDrawLocalPlayer", "ss_preview")
			hook.Remove("HUDShouldDraw", "ss_preview")
			file.Write("ss_preview/done2.txt", "ok " .. tostring(LocalPlayer():GetModel()))
			return
		end
		timer.Simple(2, function() captureNow = true end)
	end
	hook.Add("ss_preview_next", "ss", nextShot)
	timer.Simple(12, nextShot) -- give textures time to load
end
hook.Add("InitPostEntity", "ss_preview", start)
if IsValid(LocalPlayer()) then timer.Simple(1, start) end -- lua autorefresh while in game

hook.Add("CalcView", "ss_preview", function(ply, pos, angles, fov)
	if not active or not cur then return end
	local o, a, f = viewFor(ply, cur)
	return { origin = o, angles = a, fov = f, drawviewer = true }
end)
hook.Add("ShouldDrawLocalPlayer", "ss_preview", function() if active then return true end end)
hook.Add("HUDShouldDraw", "ss_preview", function() if active then return false end end)

hook.Add("PostRender", "ss_preview", function()
	if not captureNow then return end
	captureNow = false
	local data = render.Capture({ format = "png", x = 0, y = 0, w = ScrW(), h = ScrH(), alpha = false })
	if data then file.Write("ss_preview/" .. cur[5] .. ".png", data) end
	timer.Simple(0.2, function() hook.Run("ss_preview_next") end)
end)
