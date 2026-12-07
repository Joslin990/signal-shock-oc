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
	check(e:GetNumBodyGroups() == 16, "16 bodygroups (" .. e:GetNumBodyGroups() .. ")")

	-- materials Jajoff's options share must draw; the selectors' material must not
	for _, m in ipairs({ "gunpouches", "guns", "ammo", "armor_gunner", "helmet_plate" }) do
		local nodraw = bit.band(Material("signalshock/" .. m):GetInt("$flags") or 0, 4) ~= 0
		check(nodraw == (m == "helmet_plate"), "material " .. m .. (nodraw and " is $no_draw" or " draws"))
	end

	-- every loadout with every extras option: loadout 0 = ARC gear, 1 = tactical kit, 2 = kit without the vest,
	-- 3 = kit with only the vest, 4 = none; extras 0 = all, 1 = no patches, 2 = no wrist computer, 3 = no kama straps, 4 = none
	local g = SignalShockGear.Attach(e)
	local KITS = { [1] = { belt = 1, vest = 1, holster = 1, thighpouch = 1, patch = 1 },
		[2] = { belt = 1, holster = 1, thighpouch = 1, patch = 1 }, [3] = { vest = 1, patch = 1 } }
	local HIDES = { patch = 1, wristpad = 2, kamastraps = 3 }
	local PIECES = { "belt", "vest", "holster", "thighpouch", "patch", "kamastraps", "wristpad" }
	for loadout = 0, 4 do
		for extras = 0, 4 do
			e:SetBodygroup(e:FindBodygroupByName("loadout"), loadout)
			e:SetBodygroup(e:FindBodygroupByName("extras"), extras)
			SignalShockGear.Sync(e)
			local bad = {}
			for _, piece in ipairs(PIECES) do
				local v, n = bgval(g, piece)
				local on = extras ~= 4 and extras ~= HIDES[piece]
				local want
				if piece == "kamastraps" then want = (loadout == 0 and on) and 0 or n - 1
				elseif piece == "wristpad" then want = on and (loadout == 0 and 1 or 0) or n - 1
				else want = (KITS[loadout] and KITS[loadout][piece] and (piece ~= "patch" or on)) and 0 or n - 1 end
				if v ~= want then bad[#bad + 1] = string.format("%s = %s (want %s)", piece, tostring(v), want) end
			end
			check(#bad == 0, string.format("loadout %d, extras %d: gear pieces %s", loadout, extras,
				#bad == 0 and "right" or table.concat(bad, ", ")))
		end
		check(IsValid(g.ARC) and g.ARC.SSOff == (loadout ~= 0), "loadout " .. loadout .. ": ARC gear " .. ((loadout == 0) and "shown" or "hidden"))
	end
	-- every backpack choice with every loadout: 0 = standard, 1 = rucksack, 2 = assault pack, 3 = ARC pack, 4 = none
	e:SetBodygroup(e:FindBodygroupByName("extras"), 0)
	local PACKNAME = { [1] = "rucksack", [2] = "assault pack", [3] = "ARC pack", [4] = "none" }
	for loadout = 0, 4 do
		for pack = 0, 4 do
			e:SetBodygroup(e:FindBodygroupByName("loadout"), loadout)
			e:SetBodygroup(e:FindBodygroupByName("backpack"), pack)
			SignalShockGear.Sync(e)
			local choice = pack
			if pack == 0 then choice = (loadout == 0 and 3) or (loadout <= 3 and 1) or 4 end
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

	-- bodygroup menu previews get the gear and follow their bodygroups: a DModelPanel (left) and a menu's own panel that
	-- draws a NoDraw ClientsideModel itself with cam.Start3D + DrawModel, not built on DModelPanel (right, like Closetter's)
	local f = vgui.Create("DFrame"); f:SetSize(620, 460); f:SetPos(10, 10); f:SetTitle("ss_selftest previews")
	local mp = vgui.Create("DModelPanel", f); mp:Dock(LEFT); mp:SetWide(300); mp:SetModel(BODY)
	mp.Entity:SetBodygroup(mp.Entity:FindBodygroupByName("loadout"), 2)     -- tactical kit without the vest
	local cp = vgui.Create("DPanel", f); cp:Dock(FILL)
	local ce = ClientsideModel(BODY, RENDERGROUP_OPAQUE); ce:SetNoDraw(true)
	ce:SetBodygroup(ce:FindBodygroupByName("backpack"), 2)              -- ARC gear + assault pack
	ce:ResetSequence(ce:LookupSequence("idle_all_01"))
	function cp:Paint(w, h)
		local x, y = self:LocalToScreen(0, 0)
		cam.Start3D(Vector(110, 40, 50), Angle(5, 200, 0), 40, x, y, w, h)
			render.SuppressEngineLighting(true)
			render.ResetModelLighting(0.7, 0.7, 0.7)
			ce:DrawModel()
			render.SuppressEngineLighting(false)
		cam.End3D()
	end
	function cp:OnRemove() if IsValid(ce) then ce:Remove() end end
	timer.Simple(1.5, function()
		local pe = IsValid(mp) and mp.Entity
		local pg = IsValid(pe) and SignalShockGear.Get(pe)
		check(IsValid(pg), "DModelPanel preview: gear attached")
		if IsValid(pg) then
			local v, n = bgval(pg, "vest"); local b = bgval(pg, "belt")
			check(v == n - 1 and b == 0, "DModelPanel preview: tactical kit with vest off (vest " .. tostring(v) .. ", belt " .. tostring(b) .. ")")
		end
		local cg = SignalShockGear.Get(ce)
		check(IsValid(cg), "custom panel preview: gear attached")
		if IsValid(cg) then
			local p = bgval(cg, "backpack")
			check(p == 1 and IsValid(cg.ARC) and not cg.ARC.SSOff, "custom panel preview: ARC gear + assault pack (gear pack " .. tostring(p) .. ")")
		end
		hook.Add("PostRender", "ss_selftest_shot", function()             -- data/ss_selftest.jpg: both previews
			hook.Remove("PostRender", "ss_selftest_shot")
			file.Write("ss_selftest.jpg", render.Capture({ format = "jpeg", quality = 90, x = 0, y = 0, w = 640, h = 480 }))
			-- the gear really draws in a preview (not just its bodygroups set): pixels covered by a NoDraw entity drawn
			-- with ent:DrawModel() (body + gear) vs the body alone, per loadout
			local e = ClientsideModel(BODY, RENDERGROUP_OPAQUE); e:SetNoDraw(true)
			e:ResetSequence(e:LookupSequence("idle_all_01"))
			local rt = GetRenderTarget("ss_selftest_px", 256, 256)
			local function covered(draw)
				render.PushRenderTarget(rt)
				render.Clear(0, 0, 0, 255, true, true)
				cam.Start3D(Vector(110, 0, 40), Angle(5, 180, 0), 40, 0, 0, 256, 256)
					render.SuppressEngineLighting(true)
					render.ResetModelLighting(1, 1, 1)
					draw()
					render.SuppressEngineLighting(false)
				cam.End3D()
				render.CapturePixels()
				local n = 0
				for x = 0, 255, 2 do for y = 0, 255, 2 do
					local r, gg, b = render.ReadPixel(x, y)
					if r + gg + b > 0 then n = n + 1 end
				end end
				render.PopRenderTarget()
				return n
			end
			for loadout = 0, 1 do
				e:SetBodygroup(e:FindBodygroupByName("loadout"), loadout)
				local body = covered(function() SignalShockGear.OrigDrawModel(e) end)
				local all = covered(function() e:DrawModel() end)
				check(all > body * 1.03, string.format("preview draws the gear, loadout %d (%d px with gear, %d body only)", loadout, all, body))
			end
			SignalShockGear.Detach(e); e:Remove()
		end)
		timer.Simple(0.5, function()
			f:Remove()
			timer.Simple(0.5, function()
				check(not (pe and IsValid(SignalShockGear.Get(pe))), "DModelPanel preview closed: gear removed")
				check(not IsValid(SignalShockGear.Get(ce)), "custom panel preview closed: gear removed")
				finish()
			end)
		end)
	end)
end

-- custom (non-DModelPanel) preview panel close up, on request: garrysmod/data/ss_preview_run.txt holds
-- "<yaw> <bodygroup>=<v> ..." (yaw 200 = front, 20 = back); writes data/ss_preview.jpg
local function previewShot(spec)
	local args = string.Explode(" ", string.Trim(spec))
	local yaw = tonumber(args[1]) or 200
	local f = vgui.Create("DFrame"); f:SetSize(700, 700); f:SetPos(0, 0); f:SetTitle("ss preview")
	local cp = vgui.Create("DPanel", f); cp:Dock(FILL)
	local ce = ClientsideModel(BODY, RENDERGROUP_OPAQUE); ce:SetNoDraw(true)
	for i = 2, #args do
		local k, v = string.match(args[i], "^(.-)=(%d+)$")
		if k == "skin" then ce:SetSkin(tonumber(v)) elseif k then ce:SetBodygroup(ce:FindBodygroupByName(string.Replace(k, "_", " ")), tonumber(v)) end
	end
	ce:ResetSequence(ce:LookupSequence("idle_all_01"))
	local fwd = Angle(0, yaw, 0):Forward()
	function cp:Paint(w, h)
		local x, y = self:LocalToScreen(0, 0)
		cam.Start3D(Vector(0, 0, 40) - fwd * 95, Angle(0, yaw, 0), 50, x, y, w, h)
			render.SuppressEngineLighting(true)
			render.ResetModelLighting(0.8, 0.8, 0.8)
			ce:DrawModel()
			render.SuppressEngineLighting(false)
		cam.End3D()
	end
	function cp:OnRemove() if IsValid(ce) then ce:Remove() end end
	timer.Simple(1, function()
		hook.Add("PostRender", "ss_preview_shot", function()
			hook.Remove("PostRender", "ss_preview_shot")
			file.Write("ss_preview.jpg", render.Capture({ format = "jpeg", quality = 90, x = 0, y = 0, w = 700, h = 700 }))
			timer.Simple(0.2, function() if IsValid(f) then f:Remove() end end)
		end)
	end)
end
timer.Create("ss_preview_trigger", 1, 0, function()
	if file.Exists("ss_preview_run.txt", "DATA") then
		local s = file.Read("ss_preview_run.txt", "DATA") or ""
		file.Delete("ss_preview_run.txt"); previewShot(s)
	end
end)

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
