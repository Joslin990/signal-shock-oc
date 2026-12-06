-- LOCAL TEST ONLY: checks every Signal Shock bodygroup option end to end and writes the results to
-- garrysmod/data/ss_selftest.txt (also printed). Runs 12 s after joining; console: ss_selftest.
local BODY = "models/signalshock/signalshock.mdl"
local lines, fails = {}, 0
local function out(s) lines[#lines + 1] = s; print("[ss_selftest] " .. s) end
local function check(ok, what) if not ok then fails = fails + 1 end; out((ok and "PASS " or "FAIL ") .. what) end

local function finish()
	out(string.format("done: %d failure(s)", fails))
	file.Write("ss_selftest.txt", table.concat(lines, "\n") .. "\n")
end

local function bgval(e, name)
	local i = e:FindBodygroupByName(name)
	return i >= 0 and e:GetBodygroup(i) or nil, i >= 0 and e:GetBodygroupCount(i) or nil
end

local function run()
	lines, fails = {}, 0
	if not SignalShockGear or not SignalShockGear.Sync then check(false, "signalshock_gear.lua loaded") return finish() end
	local ply = LocalPlayer()
	out("gamemode: " .. tostring(engine.ActiveGamemode()) .. ", team: " .. team.GetName(ply:Team()))
	check(string.lower(ply:GetModel() or "") == BODY, "player wears the Signal Shock model (" .. tostring(ply:GetModel()) .. ")")
	check(IsValid(SignalShockGear.Get(ply)), "gear attached to the player")

	-- every bodygroup and option as a menu sees them
	local e = ClientsideModel(BODY, RENDERGROUP_OPAQUE)
	e:SetNoDraw(true)
	for _, g in ipairs(e:GetBodyGroups()) do
		local opts, blank = {}, false
		for i = 0, g.num - 1 do
			local n = g.submodels[i]
			if n == nil or n == "" then blank = true end
			opts[#opts + 1] = i .. "=" .. tostring(n)
		end
		check(not blank, string.format("bodygroup %d '%s': %s", g.id, g.name, table.concat(opts, ", ")))
	end
	check(e:GetNumBodyGroups() == 22, "22 bodygroups (" .. e:GetNumBodyGroups() .. ")")

	-- materials Jajoff's options share must draw; the selectors' material must not
	for _, m in ipairs({ "gunpouches", "guns", "ammo", "armor_gunner", "helmet_plate" }) do
		local nodraw = bit.band(Material("signalshock/" .. m):GetInt("$flags") or 0, 4) ~= 0
		check(nodraw == (m == "helmet_plate"), "material " .. m .. (nodraw and " is $no_draw" or " draws"))
	end

	-- every gear toggle in every loadout
	local g = SignalShockGear.Attach(e)
	local TOG = { belt = "belt", vest = "vest", holster = "holster", thighpouch = "thigh pouch", patch = "patch",
		kamastraps = "kama straps", wristpad = "wrist computer" }
	local KIT = { belt = true, vest = true, holster = true, thighpouch = true, patch = true }
	for loadout = 0, 2 do
		for piece, body in pairs(TOG) do
			for t = 0, 1 do
				for p2, b2 in pairs(TOG) do e:SetBodygroup(e:FindBodygroupByName(b2), 0) end
				e:SetBodygroup(e:FindBodygroupByName("loadout"), loadout)
				e:SetBodygroup(e:FindBodygroupByName(body), t)
				SignalShockGear.Sync(e)
				local v, n = bgval(g, piece)
				local want
				if KIT[piece] then want = (loadout == 1 and t == 0) and 0 or n - 1
				elseif piece == "kamastraps" then want = (loadout == 0 and t == 0) and 0 or n - 1
				else want = t == 1 and n - 1 or (loadout == 0 and 1 or 0) end
				check(v == want, string.format("loadout %d, %s = %d -> gear %s = %s (want %s)", loadout, body, t, piece, tostring(v), want))
			end
		end
		check(IsValid(g.ARC) and g.ARC.SSOff == (loadout ~= 0), "loadout " .. loadout .. ": ARC gear " .. ((loadout == 0) and "shown" or "hidden"))
	end
	-- every backpack choice with every loadout: 0 = standard, 1 = rucksack, 2 = assault pack, 3 = ARC pack, 4 = none
	for _, b2 in pairs(TOG) do e:SetBodygroup(e:FindBodygroupByName(b2), 0) end
	local PACKNAME = { [1] = "rucksack", [2] = "assault pack", [3] = "ARC pack", [4] = "none" }
	for loadout = 0, 2 do
		for pack = 0, 4 do
			e:SetBodygroup(e:FindBodygroupByName("loadout"), loadout)
			e:SetBodygroup(e:FindBodygroupByName("backpack"), pack)
			SignalShockGear.Sync(e)
			local choice = pack
			if pack == 0 then choice = (loadout == 0 and 3) or (loadout == 1 and 1) or 4 end
			local gv, gn = bgval(g, "backpack")
			local av = bgval(g.ARC, "backpack")
			local kama = bgval(g.ARC, "cama")
			local wantG = (choice == 1 and 0) or (choice == 2 and 1) or gn - 1
			local arcOn = loadout == 0 or choice == 3
			local ok = gv == wantG and av == (choice == 3 and 0 or 2) and g.ARC.SSOff == not arcOn
				and (loadout == 0 or kama == 1)                      -- outside the ARC loadout: only the ARC backpack
				and bgval(g.ARC, "gunpouch R") == 1 and bgval(g.ARC, "gunpouch L") == 1   -- never the ARC pistol holsters
			check(ok, string.format("loadout %d, backpack %d -> %s (gear pack %s, ARC pack %s, ARC drawn %s, ARC kama %s)",
				loadout, pack, PACKNAME[choice], tostring(gv), tostring(av), tostring(not g.ARC.SSOff), tostring(kama)))
		end
	end
	SignalShockGear.Detach(e)
	e:Remove()

	-- a bodygroup menu's preview (DModelPanel) gets the gear and follows its bodygroups
	local f = vgui.Create("DFrame"); f:SetSize(300, 400); f:SetPos(10, 10); f:SetTitle("ss_selftest preview")
	local mp = vgui.Create("DModelPanel", f); mp:Dock(FILL); mp:SetModel(BODY)
	mp.Entity:SetBodygroup(mp.Entity:FindBodygroupByName("loadout"), 1)
	mp.Entity:SetBodygroup(mp.Entity:FindBodygroupByName("vest"), 1)
	timer.Simple(1, function()
		local pe = IsValid(mp) and mp.Entity
		local pg = IsValid(pe) and SignalShockGear.Get(pe)
		check(IsValid(pg), "preview panel: gear attached")
		if IsValid(pg) then
			local v, n = bgval(pg, "vest"); local b = bgval(pg, "belt")
			check(v == n - 1 and b == 0, "preview panel: tactical kit with vest off (vest " .. tostring(v) .. ", belt " .. tostring(b) .. ")")
		end
		f:Remove()
		timer.Simple(0.5, function()
			check(not (pe and IsValid(SignalShockGear.Get(pe))), "preview panel closed: gear removed")
			finish()
		end)
	end)
end

concommand.Add("ss_selftest", run)
hook.Add("InitPostEntity", "ss_selftest", function() timer.Simple(12, run) end)
-- rerun on request from outside the game: create garrysmod/data/ss_selftest_run.txt
timer.Create("ss_selftest_trigger", 2, 0, function()
	if file.Exists("ss_selftest_run.txt", "DATA") then file.Delete("ss_selftest_run.txt"); run() end
end)

-- live state probe, on request from outside the game: create garrysmod/data/ss_probe_run.txt
-- writes data/ss_probe.txt (player + gear bodygroups, open panels) and data/ss_probe.jpg (the screen)
local function probe()
	local L = {}
	local function w(s) L[#L + 1] = s end
	local ply = LocalPlayer()
	w("model " .. tostring(ply:GetModel()) .. " team " .. team.GetName(ply:Team()) .. " skin " .. ply:GetSkin())
	w("thirdperson/drawlocal " .. tostring(ply:ShouldDrawLocalPlayer()))
	local parts = {}
	for _, g in ipairs(ply:GetBodyGroups()) do parts[#parts + 1] = g.name .. "=" .. ply:GetBodygroup(g.id) end
	w("player bodygroups: " .. table.concat(parts, ", "))
	local g = SignalShockGear and SignalShockGear.Get(ply)
	if IsValid(g) then
		parts = {}
		for _, b in ipairs(g:GetBodyGroups()) do parts[#parts + 1] = b.name .. "=" .. g:GetBodygroup(b.id) .. "/" .. (b.num - 1) end
		w("gear bodygroups: " .. table.concat(parts, ", ") .. " | parent ok " .. tostring(g:GetParent() == ply) .. " nodraw " .. tostring(g:GetNoDraw()))
		w("arc off " .. tostring(IsValid(g.ARC) and g.ARC.SSOff))
	else
		w("no gear on player")
	end
	local function walk(p, d)
		for _, c in ipairs(p:GetChildren()) do
			if c:IsVisible() then
				local cls = c.ClassName or c:GetClassName()
				local extra = (c.Entity and IsValid(c.Entity)) and (" entity " .. tostring(c.Entity:GetModel()) .. " gear " .. tostring(IsValid(SignalShockGear.Get(c.Entity)))) or ""
				if d <= 2 or extra ~= "" then w(string.rep("  ", d) .. tostring(cls) .. " '" .. tostring(c.GetTitle and c:GetTitle() or c:GetName()) .. "'" .. extra) end
				walk(c, d + 1)
			end
		end
	end
	w("visible panels:")
	walk(vgui.GetWorldPanel(), 0)
	file.Write("ss_probe.txt", table.concat(L, "\n") .. "\n")
	hook.Add("PostRender", "ss_probe_capture", function()
		hook.Remove("PostRender", "ss_probe_capture")
		local data = render.Capture({ format = "jpeg", quality = 80, x = 0, y = 0, w = ScrW(), h = ScrH() })
		if data then file.Write("ss_probe.jpg", data) end
	end)
end
concommand.Add("ss_probe", probe)
timer.Create("ss_probe_trigger", 1, 0, function()
	if file.Exists("ss_probe_run.txt", "DATA") then file.Delete("ss_probe_run.txt"); probe() end
end)

-- look at yourself, on request from outside the game: data/ss_view_run.txt holds a cl_playerbodygroups string (or is
-- empty); it is applied like the Playermodel menu does, then a camera in front of the player takes data/ss_view.jpg
local viewing, viewBack = false, false
hook.Add("CalcView", "ss_selftest_view", function(ply, pos, ang, fov)
	if not viewing then return end
	local fwd = Angle(0, ang.y, 0):Forward() * (viewBack and -1 or 1)
	return { origin = ply:GetPos() + Vector(0, 0, 50) + fwd * 85, angles = Angle(5, ang.y + (viewBack and 0 or 180), 0), fov = 60, drawviewer = true }
end)
hook.Add("ShouldDrawLocalPlayer", "ss_selftest_view", function() if viewing then return true end end)
timer.Create("ss_view_trigger", 1, 0, function()
	if not file.Exists("ss_view_run.txt", "DATA") then return end
	local groups = string.Trim(file.Read("ss_view_run.txt", "DATA") or "")
	file.Delete("ss_view_run.txt")
	viewBack = string.StartWith(groups, "back")
	if viewBack then groups = string.Trim(string.sub(groups, 5)) end
	if groups ~= "" then RunConsoleCommand("cl_playerbodygroups", groups) end
	timer.Simple(1.5, function()
		viewing = true
		timer.Simple(0.5, function()
			hook.Add("PostRender", "ss_view_capture", function()
				hook.Remove("PostRender", "ss_view_capture")
				local data = render.Capture({ format = "jpeg", quality = 80, x = 0, y = 0, w = ScrW(), h = ScrH() })
				if data then file.Write("ss_view.jpg", data) end
				viewing = false
				probe()
			end)
		end)
	end)
end)

-- LOCAL TEST ONLY: run a lua snippet from data/ss_lua_run.txt on the client, its print()s go to data/ss_lua_out.txt
timer.Create("ss_lua_trigger", 1, 0, function()
	if not file.Exists("ss_lua_run.txt", "DATA") then return end
	local code = file.Read("ss_lua_run.txt", "DATA") or ""
	file.Delete("ss_lua_run.txt")
	local outl = {}
	local env = setmetatable({ print = function(...) local t = {} for _, v in ipairs({ ... }) do t[#t + 1] = tostring(v) end outl[#outl + 1] = table.concat(t, " ") end }, { __index = _G })
	local fn = CompileString(code, "ss_lua_run", false)
	if isstring(fn) then outl[#outl + 1] = "compile error: " .. fn else
		setfenv(fn, env)
		local ok, err = pcall(fn)
		if not ok then outl[#outl + 1] = "error: " .. tostring(err) end
	end
	file.Write("ss_lua_out.txt", table.concat(outl, "\n") .. "\n")
end)
