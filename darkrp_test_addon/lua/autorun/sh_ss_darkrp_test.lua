-- LOCAL TEST ONLY (not part of the server addon): a DarkRP job wearing the Signal Shock model, made the spawn job, so a
-- single-player DarkRP session starts as the model. On the server, jobs come from darkrpmodification (jobs.lua).
hook.Add("loadCustomDarkRPItems", "ss_darkrp_test_job", function()
	TEAM_SIGNALSHOCK = DarkRP.createJob("Signal Shock (test)", {
		color = Color(190, 30, 30, 255),
		model = { "models/signalshock/signalshock.mdl" },
		description = "Local test job for the Signal Shock model.",
		weapons = {},
		command = "signalshock",
		max = 0,
		salary = 45,
		admin = 0,
		vote = false,
		hasLicense = false,
		category = "Citizens",
	})
	local gm = GAMEMODE or GM
	if gm then gm.DefaultTeam = TEAM_SIGNALSHOCK end
end)

-- LOCAL TEST ONLY: DarkRP's job models never apply the Playermodel menu's bodygroups/skin (cl_playerbodygroups,
-- cl_playerskin), so the C menu's bodygroup sliders did nothing in DarkRP. This applies them live to anyone wearing the
-- Signal Shock model, standing in for the server's bodygroup menu (which sets the player's bodygroups the same way).
if SERVER then
	local BODY = "models/signalshock/signalshock.mdl"
	local function apply(ply)
		if string.lower(ply:GetModel() or "") ~= BODY then return end
		local groups, skin = ply:GetInfo("cl_playerbodygroups") or "", ply:GetInfoNum("cl_playerskin", 0)
		local key = groups .. "|" .. skin
		if ply.SSTestApplied == key then return end
		ply.SSTestApplied = key
		ply:SetSkin(skin)
		local vals = string.Explode(" ", groups)
		for i = 0, ply:GetNumBodyGroups() - 1 do ply:SetBodygroup(i, tonumber(vals[i + 1]) or 0) end
	end
	timer.Create("ss_darkrp_test_bodygroups", 0.25, 0, function()
		for _, ply in ipairs(player.GetAll()) do apply(ply) end
	end)
	hook.Add("PlayerSpawn", "ss_darkrp_test_bodygroups", function(ply)
		timer.Simple(0.1, function() if IsValid(ply) then ply.SSTestApplied = nil; apply(ply) end end)
	end)
end
