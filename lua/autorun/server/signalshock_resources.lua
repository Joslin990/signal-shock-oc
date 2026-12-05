-- Makes players joining the server download what the Signal Shock playermodel needs. The server has the files (it runs
-- this addon), but players only get them if the server sends them; without this they see the model as an ERROR.
--   2827780281 = Jajoff's [Jajon] CGI 501st Legion pack (animations via models/m_anm.mdl, shared textures)
--   SIGNALSHOCK_WORKSHOP_ID = this addon's own Workshop item, once uploaded (see README, Server). While it's empty the
--   files are offered as direct downloads from the server instead (needs sv_allowdownload 1, or a FastDL sv_downloadurl;
--   slow without FastDL).
local SIGNALSHOCK_WORKSHOP_ID = ""

resource.AddWorkshop("2827780281")

if SIGNALSHOCK_WORKSHOP_ID ~= "" then
	resource.AddWorkshop(SIGNALSHOCK_WORKSHOP_ID)
	return
end

local count = 0
local function addDir(dir)
	local files, dirs = file.Find(dir .. "/*", "GAME")
	for _, f in ipairs(files or {}) do
		if not string.EndsWith(f, ".sw.vtx") then
			resource.AddSingleFile(dir .. "/" .. f)
			count = count + 1
		end
	end
	for _, d in ipairs(dirs or {}) do addDir(dir .. "/" .. d) end
end
addDir("models/signalshock")
addDir("materials/signalshock")
print("[Signal Shock] no Workshop id set: offering " .. count .. " files as direct downloads")
